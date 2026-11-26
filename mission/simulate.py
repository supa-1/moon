"""Deterministic logic demonstration, without SDK, camera, serial or ROS."""
from .debug_flow import DebugMachine


def run(config):
    if config.get('dog_approach',{}).get('enabled'):
        from .approach_simulate import run as run_approach
        return run_approach(config)
    machine=DebugMachine(config)
    state=0
    preview_closed=False
    grasp_started=None
    last=None
    for index in range(4000):
        now=index*.05
        telemetry=dict(fresh=True,pose_fresh=True,state=state,pose_stamp_ms=index*50,
                       pose=dict(position=[0.,0.,0.],orientation_xyzw=[0.,0.,0.,1.]))
        target=machine.phase == 'WALK' and now-machine.since >= .5
        actions=machine.tick(now,telemetry,preview_ready=True,target=target,
                             preview_closed=preview_closed,
                             arm_done=grasp_started is not None and now-grasp_started >= .5)
        for action in actions:
            if action == 'stand':state=config['debug']['walking_state']
            elif action == 'sit':state=config['debug']['sitting_state']
            elif action == 'close_preview':preview_closed=True
            elif action == 'start_arm':grasp_started=now
        if machine.phase != last:
            print('%6.2fs  %-12s %s'%(now,machine.phase,machine.reason))
            last=machine.phase
        if machine.phase in ('DONE','FAULT'):
            print('hardware_connected=False; simulation verifies sequencing only')
            return 0 if machine.phase == 'DONE' else 1
    raise RuntimeError('Simulation did not terminate')
