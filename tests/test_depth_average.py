from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mission.config import load
from mission.depth_average import DepthAverage,center_depth


class Tests(unittest.TestCase):
    def setUp(self):self.settings=load()['dog_approach'];self.average=DepthAverage(self.settings)
    def batch(self,values,step=.02):
        for seq,value in enumerate(values,start=1):
            now=100.+seq*step;self.average.add(value,now,seq,now)
        return self.average.summary(now)
    def test_twenty_five_samples_are_required(self):
        self.assertEqual(self.settings['depth_batch_size'],25)
        result=self.batch([1.]*24)
        self.assertIsNone(result['mean_m']);self.assertEqual(result['sample_count'],24)
    def test_invalid_and_outlier_values_are_removed_then_mean_is_used(self):
        values=[1.,1.01,1.02,1.03]*5+[0.,None,float('nan'),2.8,2.9]
        result=self.batch(values)
        self.assertEqual(result['sample_count'],25);self.assertEqual(result['invalid_count'],3)
        self.assertEqual(result['outlier_count'],2);self.assertEqual(result['inlier_count'],20)
        self.assertAlmostEqual(result['mean_m'],1.015);self.assertEqual(result['reason'],'depth_mean_ready')
    def test_not_enough_inliers_cannot_create_distance(self):
        result=self.batch([0.]*25)
        self.assertIsNone(result['mean_m']);self.assertEqual(result['reason'],'depth_batch_invalid')
    def test_fewer_than_eighteen_valid_samples_are_allowed(self):
        result=self.batch([0.]*24+[1.])
        self.assertEqual(result['inlier_count'],1);self.assertEqual(result['mean_m'],1.)
        self.assertEqual(result['reason'],'depth_mean_ready')
    def test_two_incompatible_depth_groups_are_not_averaged_together(self):
        result=self.batch([1.]*12+[2.]*12+[0.])
        self.assertIsNone(result['mean_m'])
    def test_duplicate_or_stale_frames_do_not_increase_count(self):
        self.assertTrue(self.average.add(1.,100.,1,100.))
        self.assertFalse(self.average.add(1.,100.,1,100.1))
        self.assertFalse(self.average.add(1.,100.1,2,101.))
        self.assertEqual(self.average.summary(100.2)['sample_count'],1)
    def test_old_samples_expire(self):
        self.batch([1.]*25)
        self.assertEqual(self.average.summary(110.)['sample_count'],0)
    def test_invalid_last_frames_do_not_renew_old_valid_measurements(self):
        result=self.batch([1.]*18+[0.]*7,step=.1)
        self.assertEqual(result['inlier_count'],18)
        self.assertEqual(result['reason'],'depth_mean_stale')
        self.assertAlmostEqual(result['captured_monotonic'],101.8)
    def test_bad_last_sample_does_not_discard_the_remaining_average(self):
        result=self.batch([1.]*24+[2.8])
        self.assertEqual(result['mean_m'],1.);self.assertEqual(result['reason'],'depth_mean_ready')
        self.assertEqual(result['outlier_count'],1)
    def test_exact_center_pixel_is_used(self):
        depth=np.full((100,100),2000,np.uint16);depth[50,50]=750
        value,pixel,reason=center_depth(depth,[20.,20.,80.,80.],self.settings)
        self.assertEqual(value,.75);self.assertEqual(pixel,(50,50));self.assertEqual(reason,'center_depth_valid')
    def test_invalid_center_is_not_replaced_by_neighbour(self):
        depth=np.full((100,100),1000,np.uint16);depth[50,50]=0
        value,pixel,reason=center_depth(depth,[20.,20.,80.,80.],self.settings)
        self.assertEqual(value,0.);self.assertEqual(reason,'center_depth_invalid')
    def test_nonfinite_center_is_json_safe(self):
        depth=np.full((10,10),float('nan'))
        value,pixel,reason=center_depth(depth,[0.,0.,8.,8.],self.settings)
        self.assertIsNone(value);self.assertEqual(reason,'center_depth_invalid')


if __name__=='__main__':unittest.main()
