#!/usr/bin/env python3
"""Standalone OAK RGB camera -> YOLO.predict -> draw all returned boxes.

No integrated-project imports, tracking, depth, frame voting, or motor commands.
Default: user-accepted RGB cube weights, original 1080p, 1920 inference.
"""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

PAGE=r'''<!doctype html><meta charset="utf-8"><title>独立YOLO检测</title>
<style>body{background:#111923;color:#eee;font:18px sans-serif;margin:20px}img{max-width:100%;width:1000px}pre{white-space:pre-wrap;line-height:1.5}</style>
<h2>独立YOLO检测：仅相机与模型</h2><p>没有机械狗控制、ID判定或深度计算。终端按Ctrl+C退出。</p>
<img id="frame"><pre id="state">等待相机和模型…</pre>
<script>let busy=false,lastSequence=-1;async function refresh(){if(busy)return;busy=true;try{const s=await(await fetch('/status',{cache:'no-store'})).json();
if(s.has_image&&s.sequence!==lastSequence){document.getElementById('frame').src=s.frame_url+'?sequence='+s.sequence;lastSequence=s.sequence;}
document.getElementById('state').textContent='相机：'+s.camera+'\n原图分辨率：'+s.image_size.join('×')+'\n预览格式：'+(s.preview_format==='bmp'?'BMP（无压缩）':s.preview_format)+'\n模型：'+s.model+'\n类别：'+JSON.stringify(s.names)+'\n推理尺寸：'+s.imgsz+'；置信度阈值：'+s.conf+'\n已处理帧：'+s.frames+'；有框帧：'+s.frames_with_boxes+'\n本帧检测框：'+s.box_count+'；最高置信度：'+(s.best_confidence??'无')+'\n单帧推理耗时：'+s.inference_s+'秒；画面更新距今：'+s.updated_ago_s+'秒';}
catch(e){document.getElementById('state').textContent='程序尚未启动或已经关闭，请看终端。';}finally{busy=false}}setInterval(refresh,300);refresh();</script>'''


class Viewer:
    """Only display plumbing: one bounded full-size image, no inference decisions."""
    def __init__(self,port,info,image_format='bmp'):
        self.condition=threading.Condition();self.frame_bytes=None;self.sequence=0
        self.closed=False;self.updated=None;self.info=dict(info)
        if image_format not in ('bmp','png','jpeg'):raise ValueError('Unsupported image format')
        self.image_format=image_format
        self.frame_url={'bmp':'/frame.bmp','png':'/frame.png','jpeg':'/frame.jpg'}[image_format]
        self.image_mime={'bmp':'image/bmp','png':'image/png','jpeg':'image/jpeg'}[image_format]
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path=self.path.split('?',1)[0]
                if path=='/':data=PAGE.encode('utf-8');kind='text/html; charset=utf-8'
                elif path=='/status':data=json.dumps(owner.snapshot(),ensure_ascii=False,allow_nan=False).encode('utf-8');kind='application/json'
                elif path in (owner.frame_url,'/frame'):
                    with owner.condition:data=owner.frame_bytes
                    if data is None:self.send_error(503,'Waiting for image');return
                    kind=owner.image_mime
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',kind)
                self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers()
                try:self.wfile.write(data)
                except (BrokenPipeError,ConnectionResetError):pass
            def log_message(self,*args):pass
        self.server=ThreadingHTTPServer(('127.0.0.1',port),Handler);self.server.daemon_threads=True
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()

    def snapshot(self):
        with self.condition:
            result=dict(self.info)
            result.update(updated_ago_s=None if self.updated is None else round(time.monotonic()-self.updated,2),
                          preview_format=self.image_format,frame_url=self.frame_url,has_image=self.frame_bytes is not None,sequence=self.sequence)
            return result

    def publish(self,data,info):
        with self.condition:
            self.frame_bytes=data;self.info.update(info);self.sequence+=1;self.updated=time.monotonic()

    def close(self):
        self.closed=True;self.server.shutdown();self.server.server_close();self.thread.join(timeout=2.)


def encode_image(image,image_format='bmp'):
    import cv2
    extension={'bmp':'.bmp','png':'.png','jpeg':'.jpg'}[image_format]
    parameters=[cv2.IMWRITE_JPEG_QUALITY,95] if image_format=='jpeg' else []
    ok,data=cv2.imencode(extension,image,parameters)
    if not ok:raise RuntimeError('无法编码预览画面')
    return data.tobytes()


RGB_SIZES={'360p':(640,360),'720p':(1280,720),'1080p':(1920,1080)}


def create_pipeline(dai,fps,camera_source='rgb',rgb_resolution='1080p'):
    pipeline=dai.Pipeline()
    if camera_source=='rgb':
        camera=pipeline.create(dai.node.Camera)
        camera.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        camera.setSize(1920,1080);camera.setVideoSize(1920,1080)
        camera.setPreviewSize(*RGB_SIZES[rgb_resolution])
        stream=camera.preview
    elif camera_source=='mono':
        camera=pipeline.create(dai.node.MonoCamera)
        camera.setBoardSocket(dai.CameraBoardSocket.CAM_B)
        camera.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        stream=camera.out
    else:raise ValueError('camera_source must be rgb or mono')
    camera.setFps(fps)
    output=pipeline.create(dai.node.XLinkOut);output.setStreamName('image')
    stream.link(output.input)
    return pipeline


def camera_image(packet,camera_source,rgb_resolution='1080p'):
    import numpy as np
    if camera_source=='rgb':
        image=packet.getCvFrame()
        width,height=RGB_SIZES[rgb_resolution]
        if image.shape!=(height,width,3) or image.dtype!=np.uint8:
            raise RuntimeError('Unexpected RGB frame dimensions or dtype')
        return image  # Camera node preview is already BGR; retain its color channels.
    import cv2
    return cv2.cvtColor(packet.getFrame(),cv2.COLOR_GRAY2BGR)


def detect(model,image,imgsz,confidence,device):
    # This is the entire detection decision. No tracker or project filters.
    return model.predict(source=image,imgsz=imgsz,rect=True,conf=confidence,device=device,classes=None,verbose=False)[0]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',choices=('rgb','mono'),default='rgb')
    parser.add_argument('--model',type=Path,default=None)
    parser.add_argument('--check-model',action='store_true',help='Load and infer once on a blank image; no camera or robot connection')
    parser.add_argument('--imgsz',type=int,default=None)
    parser.add_argument('--rgb-resolution',choices=tuple(RGB_SIZES),default='1080p')
    parser.add_argument('--conf',type=float,default=None)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--fps',type=float,default=20.)
    parser.add_argument('--laser',type=float,default=0.,help='IR dot projector intensity 0..1')
    parser.add_argument('--flood',type=float,default=.5,help='IR flood light intensity 0..1')
    parser.add_argument('--port',type=int,default=8766)
    parser.add_argument('--image-format',choices=('bmp','png','jpeg'),default='bmp')
    args=parser.parse_args(argv)
    if args.conf is None:args.conf=.7 if args.camera=='rgb' else .4
    width,height=RGB_SIZES[args.rgb_resolution] if args.camera=='rgb' else (640,400)
    if args.imgsz is None:args.imgsz=width
    if args.imgsz<=0 or not 0<args.conf<=1 or not args.fps>0 or not 0<=args.laser<=1 or not 0<=args.flood<=1 or not 1024<=args.port<=65535:
        parser.error('Invalid size/confidence/FPS/IR/port parameter')
    default_name='rubik_cube_rgb.pt' if args.camera=='rgb' else 'science_targets_gray.pt'
    model_path=(args.model or Path(__file__).resolve().parent/'models'/default_name).expanduser().resolve()
    if not model_path.is_file():raise FileNotFoundError('模型不存在：'+str(model_path))
    import cv2
    import torch
    from ultralytics import YOLO
    device_name=('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    camera_name='OAK RGB (CAM_A)' if args.camera=='rgb' else 'OAK mono-left (CAM_B)'
    print('独立YOLO：'+camera_name+'，不连接机械狗或机械臂。',flush=True)
    print('模型：',model_path,flush=True)
    print('SHA256：',hashlib.sha256(model_path.read_bytes()).hexdigest(),flush=True)
    model=YOLO(str(model_path))
    print('模型类别：',model.names,flush=True)
    if args.check_model:
        import numpy as np
        result=detect(model,np.zeros((height,width,3),dtype=np.uint8),args.imgsz,args.conf,device_name)
        print('模型加载和推理检查通过；未打开相机或连接机械狗。',flush=True)
        return 0
    import depthai as dai
    if str(dai.__version__).split('.')[0]!='2':raise RuntimeError('本程序使用现有DepthAI 2.x环境')
    print('推理尺寸=%s；阈值=%s；设备=%s；点阵=%s；泛光=%s'%(args.imgsz,args.conf,device_name,args.laser,args.flood),flush=True)
    viewer=Viewer(args.port,dict(model=str(model_path),camera=camera_name,names=model.names,imgsz=args.imgsz,conf=args.conf,
        frames=0,frames_with_boxes=0,box_count=0,best_confidence=None,inference_s=None,image_size=[width,height]),args.image_format)
    print('在Jetson浏览器打开：http://127.0.0.1:%s'%args.port,flush=True)
    device=None;frames=hits=0;last_log=float('-inf')
    try:
        device=dai.Device(create_pipeline(dai,args.fps,args.camera,args.rgb_resolution))
        for method,value in (('setIrLaserDotProjectorIntensity',args.laser),('setIrFloodLightIntensity',args.flood)):
            try:
                if getattr(device,method)(value) is False:print('照明设置未被设备接受：'+method,flush=True)
            except (RuntimeError,AttributeError) as exc:print('照明设置提示：'+str(exc),flush=True)
        queue=device.getOutputQueue('image',maxSize=1,blocking=False)
        while True:
            packet=queue.tryGet()
            if packet is None:time.sleep(.002);continue
            image=camera_image(packet,args.camera,args.rgb_resolution)
            began=time.monotonic()
            result=detect(model,image,args.imgsz,args.conf,device_name)
            elapsed=time.monotonic()-began
            scores=[] if result.boxes is None else result.boxes.conf.detach().cpu().tolist()
            frames+=1;hits+=int(bool(scores))
            canvas=result.plot()
            encoded=encode_image(canvas,args.image_format)
            state=dict(frames=frames,frames_with_boxes=hits,box_count=len(scores),
                       best_confidence=None if not scores else round(max(scores),4),inference_s=round(elapsed,3),
                       image_size=[image.shape[1],image.shape[0]])
            viewer.publish(encoded,state)
            if time.monotonic()-last_log>=1.:
                print(json.dumps(state,ensure_ascii=False),flush=True);last_log=time.monotonic()
    finally:
        try:
            if device is not None:device.close()
        finally:viewer.close()


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('已关闭独立YOLO检测。',flush=True)
    except Exception as exc:print('[错误]',exc,flush=True);raise SystemExit(1)
