"""Deterministic fake depth and odometry. No hardware, model, or image imports."""
from .approach_flow import ApproachMachine


def run(config):
    machine=ApproachMachine(config)
    state=0;position=0.;velocity=0.;previous=None;frozen=False
    for index in range(2400):
        now=index*.05
        position+=velocity*.05
        telemetry=dict(fresh=True,pose_fresh=True,state=state,control_mode=2,
                       pose_stamp_ms=index*50,odometry_age_s=0.,
                       pose=dict(position=[position,0.,0.],orientation_xyzw=[0.,0.,0.,1.]))
        candidate=None;measurement=None
        if machine.phase=='WALK' and now-machine.since>=.5:
            candidate=dict(captured_monotonic=now,frame_number=index,target_id=1,class_id=config['class_id'],
                           confidence=max(.9,config['dog_approach']['candidate_confidence']),bbox_xyxy=[250.,100.,380.,240.])
        if machine.phase=='PRECISION' and now-machine.since>=config['dog_approach']['depth_batch_size']/config['dog_approach']['mono_fps']:
            measurement=dict(captured_monotonic=now,frame_number=index,target_id=1,class_id=config['class_id'],
                             confidence=max(.9,config['dog_approach']['confirm_confidence']),valid=True,stable=True,stable_samples=config['dog_approach']['depth_batch_min_valid'],
                             sample_count=config['dog_approach']['depth_batch_size'],sample_span_s=1.,
                             aggregation='center_inlier_mean',center_ok=True,depth_m=1.2)
        if machine.phase=='FREEZE_VISION' and now-machine.since>=.1:frozen=True
        actions=machine.tick(now,telemetry,preview_ready=True,candidate=candidate,
                             measurement=measurement,vision_frozen=frozen)
        for action in actions:
            if action=='stand':state=6
            elif action=='sit':state=0
            elif action in ('enable','zero','release'):velocity=0.
            elif action=='forward':velocity=config['debug']['forward_sdk_command']
            elif action=='approach_forward':velocity=config['dog_approach']['advance_speed_mps']
        if machine.phase!=previous:
            print('%6.2fs  %-16s %s'%(now,machine.phase,machine.reason))
            previous=machine.phase
        if machine.phase in ('DONE','FAULT'):
            print('locked_depth_m=%s; planned_travel_m=%s; odometry_travelled_m=%.3f'%(
                machine.locked_depth_m,machine.requested_travel_m,machine.forward_progress_m))
            print('hardware_connected=False; simulation verifies sequencing only; final depth is not remeasured')
            return 0 if machine.phase=='DONE' else 1
    raise RuntimeError('Approach simulation did not terminate')
