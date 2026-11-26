from collections import deque
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'navigation/navigation_stack'))
from mission import debug_runtime,dog_shutdown
from mission.config import load
import motion_only
class Clock:
 value=0.
 def monotonic(self):return self.value
 def sleep(self,d):self.value+=max(d,.001)
class Tests(unittest.TestCase):
 def exercise(self,scenario):
  clock=Clock();calls=[]
  class Robot:
   state=0;isConnected=True;interrupted=False
   def getCurrentMotionState(self):return self.state
   def getMotionStateTimestamp(self):return int(clock.value*1000)
   def getOdometryTimestamp(self):return int(clock.value*1000)
   def getLegOdom(self):return dict(position=[0.,0.,0.],orientation=[0.,0.,0.,1.])
   def setStandUp(self):calls.append('stand');self.state=6;return True
   def setWalk(self):return True
   def setVelocity(self,x,y,z):
    calls.append(('velocity',x))
    if x and scenario=='interrupt' and not self.interrupted:self.interrupted=True;raise KeyboardInterrupt()
    return True
   def setVelocityControlFlag(self,b):calls.append(('control',b));return True
   def setSitDown(self):calls.append('sit');self.state=0;return True
   def disconnect(self):calls.append('disconnect')
  robot=Robot();controller=SimpleNamespace(robot=robot,velocity_enabled=False,connect=lambda:None)
  class Worker:
   def __init__(self,config,path,mode,execute):
    if mode!='preview' or execute:raise AssertionError('arm worker started')
    self.events=deque([(dict(event='ready'),clock.value)]);self.stopping=False;self.process=self
   def poll(self):
    if not self.stopping:
     event=dict(event='target',observation=dict(captured_monotonic=clock.value)) if scenario=='target' and clock.value>1 else dict(event='no_target')
     self.events.append((event,clock.value))
    return 130 if self.stopping else None
   def heartbeat(self,b,phase=None):pass
   def stop(self):self.stopping=True
   def close(self):calls.append('worker_closed');self.stop()
  backend=SimpleNamespace(config=SimpleNamespace(SIT_ON_EXIT=False),runtime=SimpleNamespace(RobotController=lambda:controller))
  legacy=load(ROOT/'robot_config_dog.py');legacy['dog_approach']={'enabled':False}
  with patch.object(debug_runtime,'load',return_value=legacy),patch.object(debug_runtime,'wait_arm',side_effect=AssertionError('arm port opened')),patch.object(debug_runtime,'check_firmware_configuration',side_effect=AssertionError('arm check')),patch.object(debug_runtime,'Worker',Worker),patch.object(motion_only,'load_backend',return_value=backend),patch.object(debug_runtime.time,'monotonic',clock.monotonic),patch.object(debug_runtime.time,'sleep',clock.sleep):
   if scenario=='interrupt':
    with self.assertRaises(KeyboardInterrupt):debug_runtime.run(ROOT/'robot_config_dog.py')
   else:self.assertEqual(debug_runtime.run(ROOT/'robot_config_dog.py'),0)
  self.assertEqual(robot.state,0);self.assertEqual(calls[-1],'worker_closed')
  self.assertLess(calls.index('sit'),calls.index('disconnect'));self.assertLess(calls.index('disconnect'),calls.index('worker_closed'))
  self.assertEqual(calls.count('stand'),1)
  if scenario=='interrupt':
   forward=calls.index(('velocity',.3));zero=calls.index(('velocity',0.),forward)
   release=calls.index(('control',False),zero);sit=calls.index('sit',release)
   self.assertLess(zero,release);self.assertLess(release,sit)
  return calls
 def test_detect_stop_release_sit_no_arm(self):self.exercise('target')
 def test_ctrl_c_stop_release_sit(self):self.exercise('interrupt')
 def test_forward_timeout_also_sits(self):self.exercise('timeout')
 def test_release_failure_never_reports_success_or_sits(self):
  clock=Clock();calls=[]
  robot=SimpleNamespace(setVelocity=lambda *a:True,setVelocityControlFlag=lambda b:False,setSitDown=lambda:calls.append('sit'))
  with patch.object(dog_shutdown.time,'sleep',clock.sleep),patch.object(dog_shutdown.time,'monotonic',clock.monotonic):
   self.assertFalse(dog_shutdown.stop_release_sit(SimpleNamespace(robot=robot,velocity_enabled=True),load(ROOT/'robot_config_dog.py'),None))
  self.assertEqual(calls,[])
if __name__=='__main__':unittest.main()
