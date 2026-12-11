import cv2,numpy as np,torch
from common92 import canonical,geometry
from onnx92 import CornerModel

def mask_to_quad(mask):
 c,_=cv2.findContours(np.asarray(mask,np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 if not c:raise ValueError('empty segmentation mask')
 contour=max(c,key=cv2.contourArea);hull=cv2.convexHull(contour);perimeter=cv2.arcLength(hull,True)
 for eps in [.005,.01,.02,.03,.05,.08,.12]:
  q=cv2.approxPolyDP(hull,eps*perimeter,True)
  if len(q)==4:return canonical(q.reshape(4,2)), 'convex_hull_quad'
 return canonical(cv2.boxPoints(cv2.minAreaRect(hull))), 'rotated_rectangle_fallback'

def candidate_score(mask,quality,image):
 h,w=mask.shape;s=min(1.,512/max(h,w));m=cv2.resize(mask.astype(np.uint8),None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST);gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(m.shape[1],m.shape[0]),interpolation=cv2.INTER_AREA);area=float(m.mean())
 if area<.04 or area>.985:return -1,None
 try:q,kind=mask_to_quad(m)
 except Exception:return -1,None
 hull=cv2.convexHull(np.column_stack(np.nonzero(m)[::-1]).astype(np.float32));solidity=float(m.sum()/max(1,cv2.contourArea(hull)));qm=np.zeros_like(m);cv2.fillConvexPoly(qm,q.astype(np.int32),1);iou=float(((qm>0)&(m>0)).sum()/max(1,((qm>0)|(m>0)).sum()));center=q.mean(0)/np.array([m.shape[1],m.shape[0]]);central=max(0,1-np.linalg.norm(center-.5));ring=cv2.dilate(m,np.ones((9,9),np.uint8))-m;contrast=float(gray[m>0].mean()-gray[ring>0].mean()) if ring.any() else 0.;brightness=float(np.clip((contrast+25)/75,0,1));value=area**.5*min(solidity,1)**2*iou*(.7+.3*central)*(.8+.2*brightness)*(.5+.5*float(np.clip(quality,0,1)));return float(value),dict(area_fraction=area,solidity=solidity,mask_quad_iou=iou,paper_background_contrast=contrast)

class SegmentMethod:
 def __init__(self,root,kind):
  self.root=root;self.kind=kind;self.guides=None
  if kind=='sam2':
   from sam2.build_sam import build_sam2
   from sam2.sam2_image_predictor import SAM2ImagePredictor
   from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
   self.model=build_sam2('configs/sam2.1/sam2.1_hiera_s.yaml',str(root/'weights/sam2.1_hiera_small.pt'),device='cuda').eval().requires_grad_(False);self.predictor=SAM2ImagePredictor(self.model);self.auto=SAM2AutomaticMaskGenerator(self.model,points_per_side=12,points_per_batch=16,pred_iou_thresh=.8,stability_score_thresh=.95,crop_n_layers=0,min_mask_region_area=0,output_mode='binary_mask')
  else:
   from segment_anything_hq import sam_model_registry,SamPredictor,SamAutomaticMaskGenerator
   self.model=sam_model_registry['vit_b'](checkpoint=None);self.model.load_state_dict(torch.load(root/'weights/sam_hq_vit_b.pth',map_location='cpu',weights_only=True));self.model=self.model.cuda().eval().requires_grad_(False);self.predictor=SamPredictor(self.model);self.auto=SamAutomaticMaskGenerator(self.model,points_per_side=12,points_per_batch=16,pred_iou_thresh=.8,stability_score_thresh=.95,crop_n_layers=0,min_mask_region_area=0,output_mode='binary_mask')
 def guide(self,image):
  if self.guides is None:
   self.guides=[(name,CornerModel(self.root/'weights'/filename)) for name,filename in [('sa24','fastvit_sa24_h_e_bifpn_256_fp32.onnx'),('mbv2_140','mobilenetv2_140_h_e_bifpn_256_fp32.onnx'),('t8','fastvit_t8_h_e_bifpn_256_fp32.onnx')]]
  for name,model in self.guides:
   result=model(image)
   if result['corners'] is None:continue
   try:q,H,checks=geometry(result['corners'],image.shape)
   except Exception:continue
   if checks['valid']:return q,name
  return None,None
 def __call__(self,image,guided=False):
  rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);guide_name=None
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.kind=='sam2'):
   if guided:
    q,guide_name=self.guide(image)
    if q is None:return dict(corners=None,confidence=None,error='all_DocAligner_heatmap_guides_unavailable')
    h,w=image.shape[:2];lo=q.min(0);hi=q.max(0);margin=(hi-lo)*.1;box=np.r_[np.maximum(lo-margin,[0,0]),np.minimum(hi+margin,[w-1,h-1])].astype(np.float32);self.predictor.set_image(rgb)
    kwargs=dict(box=box,multimask_output=True)
    if self.kind=='hq':kwargs['hq_token_only']=True
    masks,qualities,_=self.predictor.predict(**kwargs);candidates=[dict(segmentation=m,predicted_iou=float(s)) for m,s in zip(masks,qualities)]
   else:candidates=self.auto.generate(rgb)
  scored=[]
  for item in candidates:
   value,info=candidate_score(item['segmentation'],item.get('predicted_iou',0),image)
   if value>0:scored.append((value,item,info))
  if not scored:return dict(corners=None,confidence=None,error='no_document_like_segmentation_candidates',candidate_count=len(candidates),guide_variant=guide_name)
  value,best,info=max(scored,key=lambda x:x[0]);mask=best['segmentation'];q,fit=mask_to_quad(mask);h,w=image.shape[:2];touch=int(mask[0,:].any())+int(mask[-1,:].any())+int(mask[:,0].any())+int(mask[:,-1].any());return dict(corners=q,mask=mask,confidence=float(best.get('predicted_iou',0)),confidence_definition='pretrained mask predicted IoU; uncalibrated for this dataset',mask_selection_score=value,mask_selection_metrics=info,quad_fit=fit,candidate_count=len(candidates),guide_variant=guide_name,prompt_policy='same-image DocAligner cascade bbox +10percent margin' if guided else 'automatic12x12 point grid, no crop layers',mask_boundary_sides_touched=touch,unreliable=bool(mask.mean()>.95 and touch>=3),segmentation_model=self.kind,image_history_used=False)
