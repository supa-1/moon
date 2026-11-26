"""HTTP viewer only; no camera, model or motion initialization on import."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

PAGE=r'''<!doctype html><meta charset="utf-8"><title>独立RGB魔方检测</title>
<style>body{background:#111923;color:#eee;font:18px sans-serif;margin:20px}img{max-width:100%;width:1000px}pre{white-space:pre-wrap;line-height:1.5}</style>
<h2>独立RGB魔方检测：仅相机与模型</h2><p>仅显示魔方检测和深度；不连接机械狗、机械臂或导航。终端按Ctrl+C退出。</p>
<img id="frame"><pre id="state">等待相机和模型…</pre>
<script>let busy=false,lastSequence=-1;async function refresh(){if(busy)return;busy=true;try{const s=await(await fetch('/status',{cache:'no-store'})).json();
if(s.has_image&&s.sequence!==lastSequence){document.getElementById('frame').src=s.frame_url+'?sequence='+s.sequence;lastSequence=s.sequence;}
document.getElementById('state').textContent='相机：'+s.camera+'\n原图分辨率：'+s.image_size.join('×')+'\n预览格式：'+(s.preview_format==='bmp'?'BMP（无压缩）':s.preview_format)+'\n模型：'+s.model+'\n类别：'+JSON.stringify(s.names)+'\n推理尺寸：'+s.imgsz+'；置信度阈值：'+s.conf+'\n已处理帧：'+s.frames+'；有框帧：'+s.frames_with_boxes+'\n本帧检测框：'+s.box_count+'；最高置信度：'+(s.best_confidence??'无')+'\n单帧推理耗时：'+s.inference_s+'秒；画面更新距今：'+s.updated_ago_s+'秒'+'\n各框深度：'+JSON.stringify(s.detections,null,2);}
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


