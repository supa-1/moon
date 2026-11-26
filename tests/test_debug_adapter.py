"""Exercise the actual debug adapter with fake SDK/worker interfaces, no hardware."""
from collections import deque
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'navigation/navigation_stack'))
import motion_only
from mission import debug_runtime


class Clock:
    value=0.
    def monotonic(self):return self.value
    def sleep(self,duration):self.value+=max(duration,.001)


class DebugAdapterTests(unittest.TestCase):
    def test_slow_sdk_getter_does_not_relabel_old_feedback_as_fresh(self):
        from mission.config import load
        clock=Clock()
        class Robot:
            isConnected=True
            def getCurrentMotionState(self):return 6
            def getMotionStateTimestamp(self):return int(clock.value*1000)
            def getOdometryTimestamp(self):return int(clock.value*1000)
            def getLegOdom(self):
                clock.value+=1.
                return dict(position=[0.,0.,0.],orientation=[0.,0.,0.,1.])
        monitor=debug_runtime.Telemetry(Robot(),load())
        with patch.object(debug_runtime.time,'monotonic',clock.monotonic):
            monitor.poll(clock.value)
            clock.value+=.1
            self.assertFalse(monitor.poll(clock.value)['fresh'])

    def test_sdk_owner_sits_before_starting_rgbd_and_finishes_without_standing(self):
        clock=Clock();calls=[]
        class Robot:
            state=0
            isConnected=True
            def getCurrentMotionState(self):return self.state
            def getMotionStateTimestamp(self):return int(clock.value*1000)
            def getOdometryTimestamp(self):return int(clock.value*1000)
            def getLegOdom(self):return dict(position=[0.,0.,0.],orientation=[0.,0.,0.,1.])
            def setStandUp(self):calls.append('stand');self.state=6;return True
            def setWalk(self):calls.append('walk_mode');return True
            def setVelocity(self,x,y,z):calls.append(('velocity',x,y,z));return True
            def setVelocityControlFlag(self,value):calls.append(('control',value));return True
            def setSitDown(self):calls.append('sit');self.state=0;return True
            def disconnect(self):calls.append('disconnect')
        robot=Robot()
        controller=SimpleNamespace(robot=robot,velocity_enabled=False,connect=lambda:None,
                                   stop=lambda count:robot.setVelocity(0.,0.,0.))
        class Process:
            def __init__(self,owner):self.owner=owner
            def poll(self):
                owner=self.owner
                if owner.mode=='preview':
                    if not owner.stopping and clock.value>1.:
                        owner.events.append((dict(event='target',observation=dict(captured_monotonic=clock.value)),clock.value))
                    return 130 if owner.stopping else None
                if clock.value-owner.began>.3:
                    if not owner.emitted:
                        owner.events.append((dict(event='complete',state='STANDBY',fault='NONE'),clock.value))
                        owner.emitted=True
                    return 0
                return None
        class Worker:
            def __init__(self,config,path,mode,execute):
                self.mode,self.stopping,self.emitted=mode,False,False
                self.began=clock.value
                self.events=deque()
                self.process=Process(self)
                if mode=='preview':self.events.append((dict(event='ready'),clock.value))
                else:
                    self.assert_sitting=robot.state==0
                    if not self.assert_sitting:raise AssertionError('RGB-D started before sit')
                    calls.append('rgbd_grasp_started')
            def heartbeat(self,allowed,phase=None):pass
            def stop(self):self.stopping=True
            def close(self):self.stop()
        backend=SimpleNamespace(config=SimpleNamespace(SIT_ON_EXIT=False,STOP_COMMAND_REPEAT=1),
                                runtime=SimpleNamespace(RobotController=lambda:controller))
        from mission.config import load
        legacy=load();legacy['mode']='debug_grasp'
        with patch.object(debug_runtime,'load',return_value=legacy), patch.object(debug_runtime,'wait_arm',lambda config:None), \
             patch.object(debug_runtime,'Worker',Worker), \
             patch.object(motion_only,'load_backend',lambda path,**kwargs:backend), \
             patch.object(debug_runtime.time,'monotonic',clock.monotonic), \
             patch.object(debug_runtime.time,'sleep',clock.sleep):
            self.assertEqual(debug_runtime.run(ROOT/'robot_config.py'),0)
        self.assertLess(calls.index('sit'),calls.index('rgbd_grasp_started'))
        self.assertEqual(calls.count('stand'),1)
        self.assertEqual(robot.state,0)
        self.assertTrue(any(isinstance(c,tuple) and c[:2]==('velocity',.3) for c in calls))
        for call in calls[calls.index('sit')+1:]:
            self.assertFalse(isinstance(call,tuple) and call[0]=='velocity' and call[1]!=0)

    def test_c_board_fault_prevents_robot_connection(self):
        def blocked(config):raise RuntimeError('CAN_ERROR')
        from mission.config import load
        legacy=load();legacy['mode']='debug_grasp'
        with patch.object(debug_runtime,'load',return_value=legacy), patch.object(debug_runtime,'wait_arm',blocked), \
             patch.object(motion_only,'load_backend',return_value=SimpleNamespace(config=SimpleNamespace())):
            with self.assertRaisesRegex(RuntimeError,'CAN_ERROR'):
                debug_runtime.run(ROOT/'robot_config.py')


if __name__=='__main__':unittest.main()
