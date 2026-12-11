import cv2,numpy as np,onnxruntime as ort
class CornerModel:
 def __init__(self,path,point=False):
  options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1;self.session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider']);self.point=point;self.input=self.session.get_inputs()[0].name
 def __call__(self,image):
  h,w=image.shape[:2];x=cv2.resize(image,(256,256),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)[None].astype(np.float32)/255.;outputs=self.session.run(None,{self.input:x});named={a.name:b for a,b in zip(self.session.get_outputs(),outputs)}
  if self.point:
   points=named.get('points',outputs[0]);presence=float(np.asarray(named['has_obj']).ravel()[0]);q=np.asarray(points).reshape(4,2)*np.array([w,h]);return dict(corners=q if presence>.5 else None,confidence=presence,confidence_definition='released point-head has_obj score',output_names=list(named))
  heat=named.get('heatmap',outputs[0]);assert heat.shape[0]==1 and heat.shape[1]==4,heat.shape
  if heat.min()<-.001 or heat.max()>1.001:raise ValueError('unexpected non-probability heatmap output')
  peaks=heat[0].reshape(4,-1).max(1);corners=[]
  for channel in heat[0]:
   pred=cv2.resize(channel,(w,h),interpolation=cv2.INTER_LINEAR);pred[pred<.3]=0;u=np.uint8(np.clip(pred,0,1)*255);_,binary=cv2.threshold(u,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU);contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
   if not contours:corners=[];break
   contour=max(contours,key=cv2.contourArea);mom=cv2.moments(contour)
   if mom['m00']==0:corners=[];break
   corners.append([mom['m10']/mom['m00'],mom['m01']/mom['m00']])
  return dict(corners=np.float32(corners) if len(corners)==4 else None,confidence=float(peaks.min()),confidence_definition='minimum corner heatmap peak; uncalibrated',corner_peak_scores=peaks.tolist(),decoding='official0.3 threshold, original-size interpolation, Otsu largest-contour centroid',input_processing='BGR256x256 /255, no center crop or ImageNet normalization',output_names=list(named))
