"""Read-only full-size preview; BMP keeps every annotated pixel uncompressed."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json,threading,time
PAGE=Path(__file__).with_name('depth_preview.html').read_text(encoding='utf-8')

class PreviewWeb:
 def __init__(self,config):
  self.settings=dict(config);self.lock=threading.Lock();self.jpeg=None;self.updated=None;self.last_encoded=float('-inf');self.server=None
  self.image_format=self.settings.get('image_format','jpeg')
  if self.image_format not in ('bmp','png','jpeg'):raise ValueError('Unsupported preview image format')
  self.frame_url={'bmp':'/frame.bmp','png':'/frame.png','jpeg':'/frame.jpg'}[self.image_format]
  self.image_mime={'bmp':'image/bmp','png':'image/png','jpeg':'image/jpeg'}[self.image_format]
  self.state=dict(phase='PREHEAT',reason='等待第一帧处理',candidate_count=0,confidence=None,hit_count=0,required_samples=None,frame_age_s=None,processing_s=None,trigger_confidence=None,detector_confidence=None,max_age_s=None)
 def start(self):
  if self.settings.get('host','127.0.0.1')!='127.0.0.1':raise RuntimeError('Preview only binds localhost')
  owner=self
  class Handler(BaseHTTPRequestHandler):
   def do_GET(self):
    path=self.path.split('?',1)[0]
    if path=='/':data=PAGE.encode('utf-8');kind='text/html; charset=utf-8';code=200
    elif path=='/status.json':data=json.dumps(owner.snapshot(),ensure_ascii=False,allow_nan=False).encode('utf-8');kind='application/json';code=200
    elif path in (owner.frame_url,'/frame','/frame.jpg'):
     with owner.lock:data=owner.jpeg
     code=200 if data else 503;data=data or b'Waiting for image';kind=owner.image_mime if code==200 else 'text/plain'
    else:data=b'Not found';kind='text/plain';code=404
    self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers()
    try:self.wfile.write(data)
    except (BrokenPipeError,ConnectionResetError):pass
   def log_message(self,*args):pass
  self.server=ThreadingHTTPServer(('127.0.0.1',int(self.settings['port'])),Handler);self.server.daemon_threads=True
  self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
  from .messages import say
  say('只读相机预览','开始','在Jetson浏览器打开 http://127.0.0.1:%s'%self.server.server_address[1])
  return self
 def snapshot(self):
  with self.lock:s=dict(self.state);s['has_image']=self.jpeg is not None;s['updated_ago_s']=None if self.updated is None else round(time.monotonic()-self.updated,3)
  s['display_frame_age_s']=round(time.monotonic()-s['captured_monotonic'],3) if 'captured_monotonic' in s else None
  s['preview_format']=self.image_format;s['frame_url']=self.frame_url
  return s
 def update_state(self,status):
  # A frozen image stays frozen; odometry progress can still update its labels.
  with self.lock:self.state=dict(status)
 def publish(self,frame,detections,status):
  # Rate-limit rendering; recognition always uses the unmodified original frame.
  now=time.monotonic()
  if now-self.last_encoded<1./self.settings['fps']:return
  import cv2
  image=frame.copy()
  tolerance=status.get('center_tolerance_fraction')
  if isinstance(tolerance,(int,float)) and 0<tolerance<=1:
   middle=image.shape[1]/2
   for x in (int(middle*(1-tolerance)),int(middle*(1+tolerance))):
    cv2.line(image,(x,0),(x,image.shape[0]-1),(70,130,70),1)
  readings={tuple(item['bbox_xyxy']):item for item in status.get('box_depths',[])}
  for d in detections[:50]:
   selected=list(d.bbox_xyxy)==status.get('selected_bbox')
   x1,y1,x2,y2=map(int,d.bbox_xyxy);color=(0,220,0) if selected and status['reason'] in ('trigger_ready','depth_ready','depth_mean_ready') else (0,190,255) if selected else (180,180,180)
   cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
   cv2.putText(image,'%s %.2f'%(d.class_name,d.confidence),(max(x1,0),max(y1-6,16)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
   reading=readings.get(tuple(d.bbox_xyxy))
   if reading is not None:
    depth=reading.get('depth_m')
    label='Z=%.3fm'%depth if reading.get('reason')=='center_depth_valid' else 'Z=INVALID'+(' (%.3fm)'%depth if depth is not None else '')
    cv2.putText(image,label,(max(x1,0),min(max(y1+17,33),image.shape[0]-4)),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1)
  if status.get('center_pixel_xy') is not None:
   color=(0,220,0) if status.get('center_depth_reason')=='center_depth_valid' else (0,0,255)
   cv2.drawMarker(image,tuple(map(int,status['center_pixel_xy'])),color,cv2.MARKER_CROSS,10,1)
  cv2.putText(image,'%s | %s | samples %s/%s'%(status['phase'],status['reason'],status['hit_count'],status['required_samples']),(8,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
  mean=status.get('depth_m');draft=status.get('preview_mean_m')
  line='AVG='+('%.3fm'%mean if mean is not None else 'not ready')+' | draft='+('%.3fm'%draft if draft is not None else 'none')
  cv2.putText(image,line,(8,40),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,230,140),1)
  extension={'bmp':'.bmp','png':'.png','jpeg':'.jpg'}[self.image_format]
  parameters=[cv2.IMWRITE_JPEG_QUALITY,int(self.settings['jpeg_quality'])] if self.image_format=='jpeg' else []
  ok,encoded=cv2.imencode(extension,image,parameters)
  if not ok:raise RuntimeError('Preview image encoding failed')
  with self.lock:self.state=dict(status);self.jpeg=encoded.tobytes();self.updated=time.monotonic();self.last_encoded=now
 def close(self):
  if self.server:self.server.shutdown();self.server.server_close();self.thread.join(timeout=2);self.server=None
