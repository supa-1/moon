import sys,unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mission import worker,rgb_vision
class Tests(unittest.TestCase):
 def run_case(self,fail):
  calls=[]
  class Vision:
   n=0
   def __init__(self,c):pass
   def start(self):calls.append('start')
   def observe(self):
    self.n+=1;calls.append('observe')
    if fail or self.n>1:raise RuntimeError('end')
    return None
   def reset_trigger(self):calls.append('reset')
   def close(self):calls.append('close')
  lease=SimpleNamespace(activate=lambda:calls.append('activate'),check=lambda:calls.append('check'))
  with patch.object(rgb_vision,'RgbVision',Vision),patch.object(worker,'emit',lambda event,**k:calls.append(event)):
   with self.assertRaises(RuntimeError):worker.preview({},lease)
  self.assertEqual(calls[-1],'close')
  if fail:self.assertNotIn('ready',calls);self.assertNotIn('activate',calls)
  else:self.assertLess(calls.index('observe'),calls.index('activate'));self.assertLess(calls.index('reset'),calls.index('ready'))
 def test_ready_only_after_processed_frame(self):self.run_case(False)
 def test_failed_first_frame_never_ready(self):self.run_case(True)
if __name__=='__main__':unittest.main()
