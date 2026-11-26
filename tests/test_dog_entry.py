from pathlib import Path
import json,subprocess,sys,unittest
R=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
 def test_default_is_offline_check(self):
  p=subprocess.run([sys.executable,str(R/'run_dog_detect.py')],capture_output=True,text=True)
  self.assertEqual(p.returncode,0,p.stderr);d=json.loads(p.stdout);self.assertFalse(d['hardware_connected']);self.assertEqual(d['mode'],'debug_detect_sit')
 def test_run_needs_execute(self):
  p=subprocess.run([sys.executable,str(R/'run_dog_detect.py'),'run'],capture_output=True,text=True)
  self.assertEqual(p.returncode,2);self.assertIn('--execute',p.stderr)
 def test_simulation_finishes_without_grasp(self):
  p=subprocess.run([sys.executable,str(R/'run_dog_detect.py'),'simulate'],capture_output=True,text=True)
  self.assertEqual(p.returncode,0,p.stderr);self.assertIn('DONE',p.stdout);self.assertNotIn('GRASP',p.stdout);self.assertIn('state=0',p.stdout)
if __name__=='__main__':unittest.main()
