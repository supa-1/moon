"""No SDK/camera: exercise initial-depth lock and odometry-only movement."""
import copy
import math
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mission.config import load
from mission.approach_flow import ApproachMachine
from mission.approach_config import validate


def telemetry(now,x=0.,y=0.,yaw=0.,fresh=True,pose_fresh=True):
    return dict(state=6,fresh=fresh,pose_fresh=pose_fresh,control_mode=2,
                pose_stamp_ms=now*1000,odometry_age_s=0.,
                pose=dict(position=[x,y,0.],orientation_xyzw=[0.,0.,math.sin(yaw/2),math.cos(yaw/2)]))


def candidate(now=.1,confidence=.48):
    return dict(captured_monotonic=now,frame_number=2,target_id=1,class_id=0,
                confidence=confidence,bbox_xyxy=[250.,100.,380.,240.])


def measurement(now,depth=1.):
    return dict(captured_monotonic=now,frame_number=20,target_id=1,class_id=0,confidence=.48,
                depth_m=depth,valid=True,stable=True,stable_samples=25,center_ok=True,
                sample_count=25,sample_span_s=1.,aggregation='center_inlier_mean')


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.config=load();self.machine=ApproachMachine(self.config)

    def precision(self):
        m=self.machine;m.change('WALK',0.,'test')
        self.assertEqual(m.tick(.1,telemetry(.1),candidate=candidate()),['zero'])
        self.assertEqual(m.phase,'SEARCH_STOP')
        now=.15
        while m.phase=='SEARCH_STOP':
            m.tick(now,telemetry(now));now+=.05
        self.assertEqual(m.phase,'PRECISION')
        return now

    def lock(self,depth=1.):
        now=self.precision()
        self.machine.tick(now,telemetry(now),measurement=measurement(now,depth))
        return now

    def approach(self,depth=1.):
        now=self.lock(depth)
        self.assertEqual(self.machine.phase,'FREEZE_VISION')
        while self.machine.phase=='FREEZE_VISION':
            now+=.05;self.machine.tick(now,telemetry(now),vision_frozen=True)
        self.assertEqual(self.machine.phase,'APPROACH')
        return now

    def test_point48_candidate_stops_before_confirmation(self):
        self.precision()
        self.assertEqual(self.machine.reference['confidence'],.48)
        self.assertIsNone(self.machine.locked_depth_m)

    def test_below_threshold_and_stale_candidate_do_not_trigger(self):
        m=self.machine;m.change('WALK',0.,'test')
        self.assertEqual(m.tick(.1,telemetry(.1),candidate=candidate(confidence=.39)),['forward'])
        self.assertEqual(m.tick(1.,telemetry(1.),candidate=candidate()),['forward'])
        self.assertEqual(m.phase,'WALK')

    def test_no_candidate_stops_at_ten_seconds(self):
        m=self.machine;m.change('WALK',0.,'test')
        self.assertEqual(m.tick(10.,telemetry(10.)),['zero'])
        self.assertEqual(m.phase,'FINAL_STOP');self.assertEqual(m.outcome,'search_time_limit')

    def test_initial_depth_minus_point3_locks_plan(self):
        self.lock(1.2)
        self.assertAlmostEqual(self.machine.requested_travel_m,.9)
        self.assertEqual(self.machine.approach['stop_distance_m'],.3)

    def test_no_forward_before_camera_shutdown_ack(self):
        now=self.lock()
        for step in range(1,20):
            actions=self.machine.tick(now+step*.05,telemetry(now+step*.05),vision_frozen=False)
            self.assertEqual(actions,['zero'])
            self.assertNotIn('approach_forward',actions)
        self.assertFalse(self.machine.vision_frozen)
        self.assertEqual(self.machine.phase,'FREEZE_VISION')

    def test_no_further_visual_input_is_needed_after_lock(self):
        now=self.approach()
        bad=measurement(now);bad.update(valid=False,stable=False,depth_m=None,target_id=99)
        actions=self.machine.tick(now+.02,telemetry(now+.02,x=.01),measurement=bad)
        self.assertEqual(actions,['approach_forward'])
        self.assertEqual(self.machine.locked_depth_m,1.)
        self.assertAlmostEqual(self.machine.requested_travel_m,.7)

    def test_odometry_reaches_plan_and_stops(self):
        now=self.approach()
        x=0.
        for step in range(1,80):
            now+=.02;x+=.012
            actions=self.machine.tick(now,telemetry(now,x=x))
            if self.machine.phase=='APPROACH_BRAKE':
                # Keep this test focused on distance: begin another authorized pulse.
                self.machine.change('APPROACH',now,'test next odometry pulse')
            if self.machine.phase=='FINAL_STOP':break
        self.assertEqual(actions,['zero']);self.assertEqual(self.machine.outcome,'odometry_distance_reached')
        self.assertGreaterEqual(x,.68);self.assertLess(x,.71)

    def test_candidate_before_deadline_cancels_search_deadline(self):
        m=self.machine;m.change('WALK',0.,'test')
        m.tick(9.9,telemetry(9.9),candidate=candidate(9.9))
        for index in range(25):
            now=10.+index*.05;m.tick(now,telemetry(now))
            if m.phase=='PRECISION':break
        self.assertEqual(m.phase,'PRECISION')
        now+=.05;m.tick(now,telemetry(now),measurement=measurement(now))
        self.assertEqual(m.phase,'FREEZE_VISION');self.assertIsNone(m.outcome)

    def test_no_progress_times_out_without_claiming_arrival(self):
        now=self.approach();end=now+self.config['dog_approach']['no_progress_timeout_s']+.05
        # Simulate fresh timestamps but no actual forward displacement.
        while now<end and self.machine.phase not in ('FINAL_STOP','FAULT'):
            now+=.05;self.machine.tick(now,telemetry(now))
        self.assertEqual(self.machine.outcome,'approach_no_progress')
        self.assertEqual(self.machine.phase,'FINAL_STOP')

    def test_stale_pose_and_odom_jump_stop(self):
        for kind in ('stale','jump','lateral','yaw'):
            self.setUp();now=self.approach()
            t=telemetry(now+.02,x=.3 if kind=='jump' else 0.,y=.11 if kind=='lateral' else 0.,
                        yaw=.3 if kind=='yaw' else 0.,pose_fresh=kind!='stale')
            actions=self.machine.tick(now+.02,t)
            self.assertEqual(self.machine.phase,'FAULT',kind)
            self.assertIn('zero',actions);self.assertNotIn('approach_forward',actions)

    def test_other_target_invalid_depth_offcenter_never_approach(self):
        for change in (dict(class_id=1),dict(depth_m=None,valid=False),dict(depth_m=float('nan')),
                       dict(stable=False),dict(center_ok=False),dict(stable_samples=0),dict(sample_count=3)):
            self.setUp();now=self.precision();obs=measurement(now);obs.update(change)
            self.machine.tick(now,telemetry(now),measurement=obs)
            self.assertEqual(self.machine.phase,'PRECISION')
            self.assertIsNone(self.machine.locked_depth_m)

    def test_ids_have_no_effect_on_candidate_or_measurement_acceptance(self):
        m=self.machine;m.change('WALK',0.,'test')
        obs=candidate();obs['target_id']=None
        self.assertTrue(m.valid_candidate(obs,.1))
        m.reference=obs
        for tracking_id in (None,0,7,99,'display-only'):
            data=measurement(.2);data['target_id']=tracking_id
            self.assertTrue(m.measurement_valid(data,.2,after=.1))

    def test_one_retained_value_after_twenty_five_frames_is_allowed(self):
        self.machine.reference=candidate(.1)
        data=measurement(.2);data.update(stable_samples=1,sample_span_s=0.)
        self.assertTrue(self.machine.measurement_valid(data,.2,after=.1))

    def test_target_already_close_never_moves_backward(self):
        self.lock(.25)
        self.assertEqual(self.machine.phase,'FINAL_STOP')
        self.assertEqual(self.machine.requested_travel_m,0.)

    def test_initial_depth_too_far_does_not_start_partial_approach(self):
        self.lock(2.8)
        self.assertEqual(self.machine.phase,'FINAL_STOP')
        self.assertEqual(self.machine.outcome,'requested_travel_too_far')

    def test_invalid_stop_distance_refused_before_motion(self):
        for value in (None,0.,float('nan'),10.):
            settings=copy.deepcopy(self.config['dog_approach']);settings['stop_distance_m']=value
            with self.assertRaises(ValueError):validate(settings,self.config['motion_overrides'],self.config['debug'],for_motion=True)


if __name__=='__main__':unittest.main()
