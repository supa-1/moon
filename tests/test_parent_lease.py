import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mission.worker import ParentLease
class Tests(unittest.TestCase):
 def test_startup_grace_then_strict(self):
  with patch('mission.worker.time.monotonic',return_value=0):lease=ParentLease(.6,180)
  with patch('mission.worker.time.monotonic',return_value=10):
   self.assertFalse(lease.expired());self.assertFalse(lease.accept(0,10));self.assertEqual(lease.last,0)
   self.assertTrue(lease.accept(9.9,10));lease.activate();self.assertIsNone(lease.startup_timeout)
  with patch('mission.worker.time.monotonic',return_value=11):self.assertTrue(lease.expired())
 def test_eof_not_hidden_by_startup(self):
  lease=ParentLease(.6,180);lease.lost.set();self.assertTrue(lease.expired())
 def test_startup_bound_and_arm_strict(self):
  with patch('mission.worker.time.monotonic',return_value=0):a=ParentLease(.6,180);b=ParentLease(.6)
  with patch('mission.worker.time.monotonic',return_value=1):self.assertTrue(b.expired());self.assertFalse(a.expired())
  with patch('mission.worker.time.monotonic',return_value=181):self.assertTrue(a.expired())
if __name__=='__main__':unittest.main()
