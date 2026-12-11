import json,time,math,traceback
from pathlib import Path
import cv2,numpy as np
WIDTH,HEIGHT=1024,1448
MARGIN=.02

def canonical(points):
 p=np.asarray(points,np.float32)
 if p.shape!=(4,2) or not np.isfinite(p).all():raise ValueError('four finite corners required')
 hull=cv2.convexHull(p).reshape(-1,2)
 if len(hull)!=4:raise ValueError('corners are not a convex quadrilateral')
 center=p.mean(0);q=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))];q=np.roll(q,-int(np.argmin(q.sum(1))),axis=0)
 if cv2.contourArea(q,oriented=True)<0:q=q[[0,3,2,1]]
 e=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
 if (e[0]+e[2])>(e[1]+e[3]):q=np.roll(q,-1,axis=0)
 return q

def transform(points,H):return cv2.perspectiveTransform(np.asarray(points,np.float32).reshape(-1,1,2),H).reshape(-1,2)

def jacobian(H,x,y):
 p=transform([[x,y],[x+1,y],[x,y+1]],H);return np.stack([p[1]-p[0],p[2]-p[0]],axis=1)

def geometry(quad,shape):
 h,w=shape[:2];q=canonical(quad);area=float(cv2.contourArea(q));edges=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1);reasons=[]
 if area<w*h*.04:reasons.append('page_area_below4percent')
 if edges.min()<min(h,w)*.025:reasons.append('edge_too_short')
 normalized=q/np.array([w,h])
 if normalized.min()<-.5 or normalized.max()>1.5:reasons.append('corners_far_outside_source')
 angles=[]
 for i in range(4):
  a=q[(i-1)%4]-q[i];b=q[(i+1)%4]-q[i];angle=float(np.degrees(np.arccos(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12),-1,1))));angles.append(angle)
 if min(angles)<10 or max(angles)>170:reasons.append('extreme_quad_angle')
 dst=np.float32([[WIDTH*MARGIN,HEIGHT*MARGIN],[WIDTH*(1-MARGIN)-1,HEIGHT*MARGIN],[WIDTH*(1-MARGIN)-1,HEIGHT*(1-MARGIN)-1],[WIDTH*MARGIN,HEIGHT*(1-MARGIN)-1]])
 H=cv2.getPerspectiveTransform(q,dst);inv=np.linalg.inv(H);anis=[];areas=[]
 for y in np.linspace(HEIGHT*.2,HEIGHT*.8,3):
  for x in np.linspace(WIDTH*.2,WIDTH*.8,3):
   J=jacobian(inv,x,y);s=np.linalg.svd(J,compute_uv=False);anis.append(float(s.max()/max(s.min(),1e-10)));areas.append(abs(float(np.linalg.det(J))))
 ratio=max(areas)/max(min(areas),1e-10)
 if max(anis)>20:reasons.append('excessive_local_anisotropy')
 if ratio>60:reasons.append('excessive_projective_scale_variation')
 outside=bool(((q[:,0]<0)|(q[:,0]>w-1)|(q[:,1]<0)|(q[:,1]>h-1)).any());near=bool(((q[:,0]<w*.01)|(q[:,0]>w*.99)|(q[:,1]<h*.01)|(q[:,1]>h*.99)).any());info=dict(area_fraction=area/(w*h),corner_angles=angles,max_local_anisotropy=max(anis),projective_area_scale_ratio=ratio,cropped_page_status='predicted_corner_outside_source' if outside else 'touches_edge_possible_crop' if near else 'no_boundary_crop_evidence',valid=not reasons,reasons=reasons,safety_margin_fraction=MARGIN,orientation_policy='long_axis_portrait_without_OCR')
 return q,H,info

def fallback(image):
 h,w=image.shape[:2];s=min(WIDTH/w,HEIGHT/h);nw,nh=round(w*s),round(h*s);x=(WIDTH-nw)//2;y=(HEIGHT-nh)//2;H=np.float64([[nw/w,0,x],[0,nh/h,y],[0,0,1]]);return cv2.warpPerspective(image,H,(WIDTH,HEIGHT),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(128,128,128)),H

def preview(image,path,maxedge=650):
 h,w=image.shape[:2];s=min(1.,maxedge/max(h,w));a=cv2.resize(image,None,fx=s,fy=s,interpolation=cv2.INTER_AREA) if s<1 else image;cv2.imwrite(str(path),a,[cv2.IMWRITE_JPEG_QUALITY,90])

def save_result(root,method,row,image,pred,rois,runtime):
 dest=root/'gallery/results'/method/row.image_id;dest.mkdir(parents=True,exist_ok=True);h,w=image.shape[:2];original=image.copy();raw=pred.get('corners');status='ok';info={};q=None;H=None;attempt=None;error=pred.get('error');confidence=pred.get('confidence')
 try:
  if raw is None:raise ValueError(error or 'no_quad_prediction')
  q,H,info=geometry(raw,image.shape);attempt=cv2.warpPerspective(image,H,(WIDTH,HEIGHT),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(128,128,128));usable=info['valid'] and not pred.get('unreliable',False)
  if usable:out=attempt
  else:status='fallback';out,H=fallback(image)
 except Exception as e:
  status='failed';error=str(e);out,H=fallback(image);info.update(valid=False,reasons=[error])
 if q is not None:
  color=(0,190,0) if status=='ok' else (0,0,255);cv2.polylines(original,[np.clip(q,-2*max(h,w),2*max(h,w)).astype(np.int32)],True,color,max(2,round(max(h,w)/500)))
  for i,(x,y) in enumerate(q):cv2.circle(original,(round(float(x)),round(float(y))),max(3,round(max(h,w)/300)),color,-1);cv2.putText(original,str(i),(round(float(x))+4,round(float(y))+10),cv2.FONT_HERSHEY_SIMPLEX,max(.5,max(h,w)/2500),color,2)
 cv2.imwrite(str(dest/'overlay.jpg'),original,[cv2.IMWRITE_JPEG_QUALITY,92]);preview(original,dest/'overlay_preview.jpg');cv2.imwrite(str(dest/'rectified.png'),out);preview(out,dest/'rectified_preview.jpg')
 if attempt is not None and status!='ok':cv2.imwrite(str(dest/'attempted_rectification.png'),attempt)
 valid=cv2.warpPerspective(np.ones((h,w),np.uint8),H,(WIDTH,HEIGHT),flags=cv2.INTER_NEAREST,borderValue=0);cv2.imwrite(str(dest/'source_visibility_mask.png'),valid*255);info['source_visible_output_fraction']=float(valid.mean())
 mask=pred.get('mask')
 if mask is not None:
  mask=np.asarray(mask)
  if mask.shape!=(h,w):mask=cv2.resize(mask.astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST)
  cv2.imwrite(str(dest/'segmentation_mask.png'),(mask>0).astype(np.uint8)*255)
 details=[]
 for r in rois:
  cx,cy=float(r.cx),float(r.cy);item=dict(index=int(r.index),source_roi=[int(r.x0),int(r.y0),int(r.x1),int(r.y1)])
  try:
   p=transform([[cx,cy]],H)[0];J=jacobian(H,cx,cy);scale=math.sqrt(max(abs(float(np.linalg.det(J))),1e-10));tw,th=int(r.x1-r.x0),int(r.y1-r.y0);left=float(p[0]-tw*scale/2);top=float(p[1]-th*scale/2);C=np.float64([[1/scale,0,-left/scale],[0,1/scale,-top/scale],[0,0,1]])@H;native=cv2.warpPerspective(image,C,(tw,th),flags=cv2.INTER_LINEAR,borderValue=(128,128,128));cv2.imwrite(str(dest/f'detail_{r.index}_native_rectified.png'),native)
   x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)));x1,y1=min(WIDTH,int(np.ceil(p[0]+tw*scale/2))),min(HEIGHT,int(np.ceil(p[1]+th*scale/2)))
   if x1>x0 and y1>y0:cv2.imwrite(str(dest/f'detail_{r.index}_actual_output.png'),out[y0:y1,x0:x1])
   item.update(local_output_pixels_per_source_pixel=scale,native_rectified=f'detail_{r.index}_native_rectified.png',actual_output=f'detail_{r.index}_actual_output.png' if x1>x0 and y1>y0 else None,detail_center_inside_predicted_quad=bool(q is not None and cv2.pointPolygonTest(q,(cx,cy),False)>=0))
  except Exception as e:item['error']=str(e)
  details.append(item)
 data=dict(image_id=row.image_id,method=method,status=status,error=error,confidence=confidence,confidence_definition=pred.get('confidence_definition'),processing_seconds=float(runtime),raw_predicted_corners=np.asarray(raw).tolist() if raw is not None else None,canonical_corners=q.tolist() if q is not None else None,used_transform=H.tolist(),geometry=info,details=details,has_segmentation_mask=mask is not None,metadata={k:v for k,v in pred.items() if k not in ['corners','mask','confidence','error']},output_size=[WIDTH,HEIGHT],source='original_full_JPEG_decode',fallback='original_aspect_preserving_letterbox' if status!='ok' else None,enhancement=False)
 (dest/'result.json').write_text(json.dumps(data,indent=2));return data
