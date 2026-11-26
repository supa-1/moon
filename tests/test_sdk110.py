from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys,tempfile,unittest,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mission import sdk110
from mission.config import load
from mission.debug_flow import DebugMachine
ROOT=Path(__file__).resolve().parents[1]
class SdkLoaderTests(unittest.TestCase):
 def make(self,root):
  p=Path(root)/'site-packages/bpx_sdk'
  sdk=SimpleNamespace(__file__=str(p/'__init__.py'),__version__='1.0.10',_native=SimpleNamespace(__file__=str(p/'_bpx_sdk.so')),MotionLevelControl=object,RequestRobotState=object,MotionState=SimpleNamespace(LyingDown=0,SitDown=3,Motion=6))
  dist=SimpleNamespace(version='1.0.10',locate_file=lambda name:p)
  return sdk,dist
 def test_installed_path_wins_over_old_sdk_path(self):
  with tempfile.TemporaryDirectory() as d:
   sdk,dist=self.make(d);oldpaths=list(sys.path)
   def imp(name):
    self.assertEqual(Path(sys.path[0]),Path(sdk.__file__).parent.parent);return sdk
   with patch.object(sdk110.metadata,'distribution',return_value=dist),patch.dict(sys.modules,{'bpx_sdk':None}),patch.object(sdk110,'verify_runtime',return_value=[]),patch.object(sdk110.importlib,'import_module',side_effect=imp):self.assertIs(sdk110.load_sdk(),sdk)
   self.assertEqual(sys.path,oldpaths)
 def test_wrong_cached_old_module_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   sdk,dist=self.make(d);sdk.__version__='1.0.2'
   with patch.object(sdk110.metadata,'distribution',return_value=dist),patch.dict(sys.modules,{'bpx_sdk':sdk}):
    with self.assertRaises(RuntimeError):sdk110.load_sdk()
 def test_mixed_native_library_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   sdk,dist=self.make(d);sdk._native.__file__=str(Path(d)/'old/_bpx_sdk.so')
   with patch.object(sdk110.metadata,'distribution',return_value=dist),patch.dict(sys.modules,{'bpx_sdk':sdk}):
    with self.assertRaises(RuntimeError):sdk110.load_sdk()
 def test_old_distribution_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   sdk,dist=self.make(d);dist.version='1.0.2'
   with patch.object(sdk110.metadata,'distribution',return_value=dist):
    with self.assertRaises(RuntimeError):sdk110.load_sdk()
class RuntimeLibraryTests(unittest.TestCase):
 def test_loaded_old_library_override_is_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   package=Path(d)/'bpx_sdk';library=package/'lib/libbpx_sdk_aarch64.so';library.parent.mkdir(parents=True);library.write_bytes(b'sdk110')
   hashes=json.dumps({'aarch64':hashlib.sha256(library.read_bytes()).hexdigest()})
   original=Path.read_text
   def read(path,*args,**kwargs):
    if path.name=='sdk110_runtime_hashes.json':return hashes
    if path.as_posix()=='/proc/self/maps':return '1-2 r-xp 0 0 0 '+str(library)
    return original(path,*args,**kwargs)
   with patch.object(sdk110.sys,'platform','linux'),patch.object(sdk110.platform,'machine',return_value='aarch64'),patch.object(Path,'read_text',read):
    self.assertEqual(sdk110.verify_runtime(package),[str(library.resolve())])
   def old_read(path,*args,**kwargs):
    if path.as_posix()=='/proc/self/maps':return '1-2 r-xp 0 0 0 '+str(Path(d)/'old/libbpx_sdk_aarch64.so')
    return read(path,*args,**kwargs)
   with patch.object(sdk110.sys,'platform','linux'),patch.object(sdk110.platform,'machine',return_value='aarch64'),patch.object(Path,'read_text',old_read):
    with self.assertRaises(RuntimeError):sdk110.verify_runtime(package)

class Flow110Tests(unittest.TestCase):
 def setUp(self):self.c=load(ROOT/'robot_config_dog.py')
 def f(self,t,state=6,pose=True):return dict(fresh=True,pose_fresh=pose,state=state,control_mode=2,pose_stamp_ms=int(t*1000),pose=dict(position=[0,0,0],orientation_xyzw=[0,0,0,1]))
 def test_ten_second_deadline_never_sends_forward(self):
  m=DebugMachine(self.c);m.change('WALK',0,'test')
  self.assertEqual(m.tick(9.99,self.f(9.99)),['forward'])
  self.assertEqual(m.tick(10,self.f(10)),['zero']);self.assertEqual(m.phase,'STOP');self.assertEqual(m.outcome,'time_limit')
 def test_detection_zero_same_tick_and_latched_stop(self):
  m=DebugMachine(self.c);m.change('WALK',0,'test')
  self.assertEqual(m.tick(.1,self.f(.1),target=True),['zero']);self.assertEqual(m.outcome,'cube_detected')
  self.assertNotIn('forward',m.tick(.12,self.f(.12)))
 def test_visible_before_first_forward_stops(self):
  m=DebugMachine(self.c);m.change('WALK_READY',0,'test')
  self.assertEqual(m.tick(.1,self.f(.1),target=True),['zero']);self.assertEqual(m.phase,'STOP')
 def test_state_three_is_transition_not_completion(self):
  m=DebugMachine(self.c);m.change('SIT',0,'test');m.tick(.1,self.f(.1,3));self.assertEqual(m.phase,'SIT')
  m.tick(.2,self.f(.2,0));self.assertEqual(m.phase,'SETTLE')
 def test_lie_completion_needs_fresh_state_not_continuing_odom(self):
  m=DebugMachine(self.c);m.change('SIT',0,'test');m.tick(.1,self.f(.1,0,False));m.tick(2,self.f(2,0,False));self.assertEqual(m.phase,'DONE')
 def test_stale_state_never_confirms_completion(self):
  m=DebugMachine(self.c);m.change('SETTLE',0,'test');f=self.f(2,0);f['fresh']=False;m.tick(2,f);self.assertEqual(m.phase,'FAULT')
 def test_no_odom_still_blocks_forward(self):
  m=DebugMachine(self.c);m.change('WALK_READY',0,'test')
  self.assertEqual(m.tick(.1,self.f(.1,pose=False)),['zero']);self.assertEqual(m.phase,'WALK_READY')
 def test_remote_mode_does_not_send_forward(self):
  m=DebugMachine(self.c);m.change('WALK',0,'test');f=self.f(.1);f['control_mode']=1
  self.assertNotIn('forward',m.tick(.1,f));self.assertEqual(m.phase,'FAULT')
 def test_hard_estop_blocks(self):
  m=DebugMachine(self.c);m.change('WALK',0,'test');f=self.f(.1);f['hard_estop']=1
  self.assertNotIn('forward',m.tick(.1,f));self.assertEqual(m.phase,'FAULT')
if __name__=='__main__':unittest.main()
