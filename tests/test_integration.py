from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import time
import unittest
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'navigation/navigation_stack'))
from mission.config import load,master
from mission.debug_flow import DebugMachine,PoseStability
from mission.interlock import TaskInterlock
from motion_feedback import MotionExecutor
from motion_command import CommandShaper


def telemetry(t,state=6,x=0.,fresh=True,stamp=None):
    return dict(fresh=fresh,pose_fresh=fresh,state=state,pose_stamp_ms=t*1000 if stamp is None else stamp,
                pose=dict(position=[x,0.,0.],orientation_xyzw=[0.,0.,0.,1.]))


class DebugFlowTests(unittest.TestCase):
    def setUp(self):
        self.config=load();self.config['mode']='debug_grasp'

    def drive(self,*,missing_target=False,missing_sit=False,drift=False):
        machine=DebugMachine(self.config)
        state=0;closed=False;arm=None;records=[]
        for i in range(4000):
            now=i*.05
            target=not missing_target and machine.phase=='WALK' and now-machine.since >= .3
            x=.1 if drift and machine.phase=='GRASP' else 0.
            actions=machine.tick(now,telemetry(now,state,x),preview_ready=True,target=target,
                                 preview_closed=closed,arm_done=arm is not None and now-arm>.3)
            records.extend((machine.phase,action) for action in actions)
            for action in actions:
                if action=='stand':state=6
                elif action=='sit' and not missing_sit:state=0
                elif action=='close_preview':closed=True
                elif action=='start_arm':arm=now
            if machine.phase in ('DONE','FAULT'):break
        return machine,records

    def test_complete_order_and_no_auto_restart(self):
        machine,records=self.drive()
        actions=[a for _,a in records]
        self.assertEqual(machine.phase,'DONE')
        self.assertIn('zero',actions[actions.index('forward')+1:actions.index('release')])
        for before,after in (('stand','forward'),('zero','release'),
                             ('release','sit'),('sit','close_preview'),('close_preview','start_arm')):
            self.assertLess(actions.index(before),actions.index(after))
        self.assertEqual(actions.count('start_arm'),1)
        self.assertEqual(machine.tick(500.,telemetry(500.,3)),[])

    def test_no_target_times_out_without_grasp(self):
        machine,records=self.drive(missing_target=True)
        self.assertEqual(machine.phase,'FAULT')
        self.assertNotIn('start_arm',[a for _,a in records])

    def test_sit_not_confirmed_never_grasps(self):
        machine,records=self.drive(missing_sit=True)
        self.assertEqual(machine.phase,'FAULT')
        self.assertNotIn('start_arm',[a for _,a in records])

    def test_body_moves_during_grasp_cancels(self):
        machine,records=self.drive(drift=True)
        self.assertEqual(machine.phase,'FAULT')
        self.assertIn('cancel_worker',[a for _,a in records])

    def test_stale_feedback_stops_forward(self):
        machine=DebugMachine(self.config)
        machine.phase='WALK'
        actions=machine.tick(.1,telemetry(.1,fresh=False),preview_ready=True)
        self.assertEqual(machine.phase,'FAULT')
        self.assertIn('zero',actions)
        self.assertNotIn('forward',actions)

    def test_frozen_pose_cannot_establish_stop(self):
        proof=PoseStability(self.config)
        for i in range(60):
            self.assertFalse(proof.update(telemetry(i*.05,stamp=1),i*.05,.5))

    def test_vision_stall_stops_walking(self):
        machine=DebugMachine(self.config);machine.phase='WALK'
        actions=machine.tick(.1,telemetry(.1),vision_alive=False)
        self.assertEqual(machine.phase,'FAULT');self.assertIn('zero',actions)

    def test_roll_changes_invalidate_stability(self):
        proof=PoseStability(self.config)
        for i in range(12):proof.update(telemetry(i*.1),i*.1,.5)
        t=telemetry(1.2);t['pose']['orientation_xyzw']=[.1,0.,0.,.995]
        self.assertFalse(proof.update(t,1.2,.5))


class LeaseTests(unittest.TestCase):
    def packet(self,seq=1,session='new',allowed=True,stamp=10.):
        return json.dumps(dict(schema='bpx-task-lease-v1',session=session,seq=seq,
                               allow_navigation=allowed,monotonic_s=stamp))

    def test_default_hold_expiry_and_replay(self):
        lease=TaskInterlock('new')
        self.assertFalse(lease.is_allowed(10.))
        self.assertTrue(lease.receive(self.packet(),10.))
        self.assertTrue(lease.is_allowed(10.1))
        self.assertFalse(lease.is_allowed(10.36))
        self.assertFalse(lease.receive(self.packet(),10.37))

    def test_old_session_and_nonfinite_timestamp_rejected(self):
        lease=TaskInterlock('new')
        self.assertFalse(lease.receive(self.packet(session='old'),10.))
        self.assertFalse(lease.receive(self.packet(stamp=float('nan')),10.))
        self.assertFalse(lease.is_allowed(10.))

    def test_last_send_rechecks_permission_after_blocking_feedback(self):
        sends=[]
        controller=SimpleNamespace(velocity_enabled=True,send=lambda f,y:sends.append((f,y)))
        feedback=SimpleNamespace(poll=lambda now:None,check=lambda now:True,fault=None,
                                 record_command=lambda *args:None)
        executor=MotionExecutor(controller,feedback,CommandShaper(),lambda event:None)
        prepared=dict(ready=True,sdk_forward=.3,sdk_yaw=0.,requested_vx_mps=.05,requested_wz_rps=0.)
        lease=TaskInterlock('new')
        executor.step(prepared,time.monotonic(),enabled=True,phase='running',
                      sample_latest=lambda:lease.gate(prepared,time.monotonic()))
        self.assertEqual(sends,[(0.,0.)])


class ConfigurationTests(unittest.TestCase):
    def test_single_entry_uses_rgb_competition_weight(self):
        config=load()
        self.assertEqual(config['mode'],'debug_detect_sit')
        vision=json.loads(Path(config['vision_config']).read_text(encoding='utf-8'))
        self.assertTrue(Path(vision['yolo_checkpoint']).is_file())
        self.assertEqual(Path(vision['yolo_checkpoint']).name,'science_targets_rgb.pt')
        self.assertIsNone(vision['target_class_id'])
        self.assertEqual(config['dog_approach']['target_class_ids'],[0,1,2])
        self.assertEqual(config['gripper']['open_position'],350)


if __name__=='__main__':unittest.main()
