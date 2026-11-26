"""Camera/YOLO worker diagnosis only; no robot SDK or motor commands."""
import argparse,os,time
from pathlib import Path
from mission.config import ROOT,load
from mission.runtime import Worker

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'robot_config_dog.py');p.add_argument('--timeout',type=float,default=90);p.add_argument('--frames',type=int,default=5);a=p.parse_args()
 if a.timeout<=0 or a.frames<1:p.error('timeout and frames must be positive')
 c=load(a.config)
 if c['mode']!='debug_detect_sit':raise RuntimeError('Use robot_config_dog.py')
 os.environ['BPX_VISION_TRACE']='1'
 print('仅相机和YOLO诊断，不连接机械狗、机械臂或夹爪。',flush=True)
 print('子进程解释器：',c['vision_python'],flush=True)
 w=Worker(c,a.config.resolve(),'preview',False);start=time.monotonic();count=0
 try:
  while time.monotonic()-start<a.timeout:
   w.heartbeat(True)
   while w.events:
    e,received=w.events.popleft();print('诊断事件：',e,flush=True)
    if e.get('event')=='error':raise RuntimeError(str(e))
    if e.get('event') in ('target','no_target'):
     count+=1
     if count>=a.frames:print('连续帧诊断完成',flush=True);return 0
   code=w.process.poll()
   if code is not None:raise RuntimeError('worker exited: '+str(code))
   time.sleep(.05)
  raise RuntimeError('诊断超时，请保留最后的阶段日志和线程栈')
 finally:w.close()
if __name__=='__main__':
 try:raise SystemExit(main())
 except KeyboardInterrupt:raise SystemExit(130)
 except Exception as e:print('[诊断失败]',e,flush=True);raise SystemExit(1)
