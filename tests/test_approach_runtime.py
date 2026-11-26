"""Actual orchestration with fake SDK, worker, feedback, and time; no hardware."""
from collections import deque
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'navigation/navigation_stack'))
from mission import debug_runtime,approach_flow
from mission.config import load
import motion_only


class RuntimeTests(unittest.TestCase):
    def exercise(self,scenario='success'):
        calls=[];workers=[];machines=[]
        class Clock:
            value=0.
            def monotonic(self):return self.value
            def sleep(self,dt):
                dt=max(dt,.001);self.value+=dt;robot.position+=robot.velocity*dt
        clock=Clock()
        class Robot:
            state=0;isConnected=True;position=0.;velocity=0.;interrupted=False
            def getCurrentMotionState(self):return self.state
            def getControlMode(self):return 2
            def getHardEstop(self):return 0
            def getMotionStateTimestamp(self):return int(clock.value*1000)
            def getOdometryTimestamp(self):return int(clock.value*1000)
            def getLegOdom(self):return dict(position=[self.position,0.,0.],orientation=[0.,0.,0.,1.])
            def setStandUp(self):calls.append('stand');self.state=6;return True
            def setWalk(self):return None
            def setVelocity(self,x,y,z):
                calls.append(('velocity',x,clock.value));self.velocity=x
                if x and workers and workers[0].phase=='WALK' and scenario=='interrupt_search' and not self.interrupted:
                    self.interrupted=True;raise KeyboardInterrupt()
                if x and workers and workers[0].phase=='APPROACH':
                    if not workers[0].frozen:raise AssertionError('Moved before camera closed acknowledgment')
                    calls.append('approach_forward')
                    if scenario=='interrupt' and not self.interrupted:
                        self.interrupted=True;raise KeyboardInterrupt()
                return True
            def setVelocityControlFlag(self,enabled):calls.append(('control',enabled));return None
            def setSitDown(self):calls.append('sit');self.state=0;return True
            def disconnect(self):calls.append('disconnect')
        robot=Robot();controller=SimpleNamespace(robot=robot,velocity_enabled=False,connect=lambda:None)
        class Worker:
            def __init__(self,config,path,mode,execute):
                if mode!='preview' or execute:raise AssertionError('Arm worker started')
                self.events=deque([(dict(event='ready'),clock.value)])
                self.phase='WAIT_READY';self.phase_since=clock.value;self.stopping=False
                self.process=self;self.frozen=False;self.reference=None;self.progress=None
                workers.append(self)
            def poll(self):
                if self.stopping:return 130
                now=clock.value
                if (self.phase in ('WALK_READY','WALK') and now>.5 and scenario!='no_target' and
                        (scenario!='late_target' or (self.phase=='WALK' and now-self.phase_since>=9.8))):
                    event=dict(event='target',observation=dict(captured_monotonic=now,frame_number=int(now*1000),
                        target_id=1,class_id=0,confidence=.48,bbox_xyxy=[250.,100.,380.,250.]))
                elif self.phase=='PRECISION':
                    event=dict(event='measurement',observation=dict(captured_monotonic=now,frame_number=int(now*1000),
                        target_id=2 if scenario=='other_target' else 1,class_id=0,confidence=.48,
                        valid=scenario!='bad_depth',stable=True,stable_samples=25,depth_m=1.,center_ok=True,
                        sample_count=25,sample_span_s=1.,aggregation='center_inlier_mean'))
                elif self.phase=='FREEZE_VISION' and scenario!='no_ack':
                    self.frozen=True;event=dict(event='held',observation=dict(frozen=True))
                elif self.frozen:event=dict(event='held',observation=dict(frozen=True))
                else:event=dict(event='no_target')
                self.events.append((event,now));return None
            def heartbeat(self,allowed,phase=None,reference=None,motion_progress=None):
                if phase!=self.phase:self.phase_since=clock.value
                self.phase=phase;self.reference=reference;self.progress=motion_progress
            def stop(self):self.stopping=True
            def close(self):self.stop();calls.append('worker_closed')
        backend=SimpleNamespace(config=SimpleNamespace(SIT_ON_EXIT=False),runtime=SimpleNamespace(RobotController=lambda:controller))
        real_machine=approach_flow.ApproachMachine
        def create(*args):
            machine=real_machine(*args);machines.append(machine);return machine
        with contextlib.redirect_stdout(io.StringIO()),patch.object(debug_runtime,'Worker',Worker),\
             patch.object(debug_runtime,'wait_arm',side_effect=AssertionError('Arm USB opened')),\
             patch.object(debug_runtime,'check_firmware_configuration',side_effect=AssertionError('Arm firmware checked')),\
             patch.object(motion_only,'load_backend',return_value=backend),\
             patch.object(approach_flow,'ApproachMachine',side_effect=create),\
             patch.object(debug_runtime.time,'monotonic',clock.monotonic),patch.object(debug_runtime.time,'sleep',clock.sleep):
            if scenario in ('interrupt','interrupt_search'):
                with self.assertRaises(KeyboardInterrupt):debug_runtime.run(ROOT/'robot_config_dog.py')
            else:self.assertEqual(debug_runtime.run(ROOT/'robot_config_dog.py'),0)
        self.assertEqual(robot.state,0)
        self.assertLess(calls.index('sit'),calls.index('disconnect'))
        self.assertLess(calls.index('disconnect'),calls.index('worker_closed'))
        self.assertEqual(calls.count('stand'),1)
        return calls,robot,machines[0],workers[0]

    def test_success_camera_closed_then_odometry_distance_then_release_sit(self):
        calls,robot,machine,worker=self.exercise()
        self.assertIn('approach_forward',calls);self.assertTrue(worker.frozen)
        self.assertEqual(machine.outcome,'odometry_distance_reached')
        self.assertAlmostEqual(machine.requested_travel_m,.7)
        self.assertGreaterEqual(machine.forward_progress_m,.68)
        self.assertLess(machine.forward_progress_m,.73)

    def test_camera_no_ack_never_approaches(self):
        calls,_,machine,_=self.exercise('no_ack')
        self.assertNotIn('approach_forward',calls)
        self.assertEqual(machine.outcome,'camera_freeze_timeout')

    def test_bad_depth_never_approaches(self):
        calls,_,machine,_=self.exercise('bad_depth')
        self.assertNotIn('approach_forward',calls)
        self.assertEqual(machine.outcome,'confirmation_failed')

    def test_changed_tracking_id_does_not_block_averaged_depth(self):
        calls,_,machine,_=self.exercise('other_target')
        self.assertIn('approach_forward',calls)
        self.assertEqual(machine.outcome,'odometry_distance_reached')

    def test_ctrl_c_during_approach_zero_release_sit_disconnect(self):
        calls,_,_,_=self.exercise('interrupt')
        forward=calls.index('approach_forward')
        zero=next(i for i in range(forward+1,len(calls)) if isinstance(calls[i],tuple) and calls[i][:2]==('velocity',0.))
        release=calls.index(('control',False),zero)
        self.assertLess(zero,release);self.assertLess(release,calls.index('sit',release))

    def test_missing_stop_distance_refused_before_connecting(self):
        config=load();config['dog_approach']['stop_distance_m']=None
        with patch.object(debug_runtime,'load',return_value=config),patch.object(motion_only,'load_backend') as backend:
            with self.assertRaises(ValueError):debug_runtime.run(ROOT/'robot_config_dog.py')
            backend.assert_not_called()

    def test_no_detection_for_ten_seconds_stops_and_lies_down(self):
        calls,robot,machine,_=self.exercise('no_target')
        self.assertEqual(machine.outcome,'search_time_limit')
        self.assertIsNone(machine.detected_at)
        self.assertNotIn('approach_forward',calls)
        self.assertGreaterEqual(robot.position,2.99)
        self.assertLess(robot.position,3.05)

    def test_detection_near_deadline_completes_approach_after_ten_seconds(self):
        calls,_,machine,_=self.exercise('late_target')
        self.assertGreaterEqual(machine.detected_at,9.8)
        self.assertEqual(machine.outcome,'odometry_distance_reached')
        self.assertIn('approach_forward',calls)
        self.assertGreater(machine.since,10.)

    def test_ctrl_c_while_searching_zeroes_releases_and_lies_down(self):
        calls,_,_,_=self.exercise('interrupt_search')
        forward=next(i for i,c in enumerate(calls) if isinstance(c,tuple) and c[0]=='velocity' and c[1]>0)
        zero=next(i for i in range(forward+1,len(calls)) if isinstance(calls[i],tuple) and calls[i][:2]==('velocity',0.))
        release=calls.index(('control',False),zero)
        self.assertLess(zero,release)
        self.assertLess(release,calls.index('sit',release))


if __name__=='__main__':unittest.main()
