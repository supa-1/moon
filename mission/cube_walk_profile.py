"""Adapt the small dog-only parameter file to the existing tested state machine."""
import json
from pathlib import Path


def adapt(module):
    base=json.loads(Path(__file__).with_name('cube_walk_defaults.json').read_text(encoding='utf-8'))
    r,c,s,d,a,p = module.ROBOT,module.CAMERA,module.SEARCH,module.RANGING,module.APPROACH,module.PREVIEW
    base['MODE']='debug_detect_sit'
    base['PATHS'].update(vision_python=module.PYTHON,robot_backend='navigation/motion_controller',
                         arm_port='/dev/unused_arm',gripper_port='/dev/unused_gripper')
    base['DEBUG'].update(forward_sdk_command=s['speed_mps'],max_forward_s=s['max_forward_s'],
                         stand_timeout_s=r['stand_timeout_s'],sit_timeout_s=r['sit_timeout_s'])
    base['TASK'].update(trigger_confidence=c['confidence'],max_cycles=1,startup_timeout_s=180.)
    base['VISION'].update(yolo_checkpoint=module.MODEL,target_class_id=0,yolo_confidence=c['confidence'],
                         yolo_image_size=c['imgsz'],fps=c['fps'],frame_timeout_s=c['frame_timeout_s'],
                         max_frame_age_s=c['max_frame_age_s'],sync_tolerance_s=c['sync_tolerance_s'],
                         laser_intensity=c['laser_intensity'],flood_intensity=c['flood_intensity'])
    base['MOTION'].update(ROBOT_IP=r['ip'],ROBOT_CONTROL_ENABLED=True,COMMAND_RATE_HZ=r['command_rate_hz'],
                         ROBOT_CONNECT_TIMEOUT_S=r['connect_timeout_s'],STAND_TIMEOUT_S=r['stand_timeout_s'],SIT_ON_EXIT=False)
    base['DOG_APPROACH'].update(enabled=True,camera_source='oak_rgb',rgb_resolution=c['rgb_resolution'],
        yolo_checkpoint=module.MODEL,model_profiles={'oak_rgb':module.MODEL},target_class_ids=[0],target_class_names={0:'rubik_cube'},
        candidate_confidence=c['confidence'],confirm_confidence=c['confidence'],candidate_image_size=c['imgsz'],confirm_image_size=c['imgsz'],
        search_timeout_s=s['max_forward_s'],mono_fps=c['fps'],ir_laser_intensity=c['laser_intensity'],ir_flood_intensity=c['flood_intensity'],
        depth_sync_tolerance_s=c['sync_tolerance_s'],depth_batch_size=d['batch_frames'],depth_batch_min_valid=d['minimum_valid_frames'],
        depth_batch_window_s=d['batch_window_s'],confirm_timeout_s=d['confirmation_timeout_s'],depth_min_m=d['min_depth_m'],
        depth_max_m=d['max_depth_m'],max_measurement_age_s=d['max_measurement_age_s'],center_tolerance_fraction=d['center_tolerance_fraction'],
        stop_distance_m=a['stop_distance_m'],advance_speed_mps=a['speed_mps'],advance_pulse_s=a['pulse_s'],
        max_approach_travel_m=a['max_travel_m'],approach_timeout_s=a['timeout_s'],odometry_stop_tolerance_m=a['stop_tolerance_m'],
        camera_depth_per_forward_meter=a['camera_depth_per_forward_meter'],depth_diagnostic_file='logs/cube_walk_last_depth.json')
    base['PREVIEW_UI'].update(p)
    if getattr(module,'NAVIGATION_SCAN',False):
        base['DOG_APPROACH']['search_timeout_s']=None
        base['DOG_APPROACH']['depth_diagnostic_file']='logs/cube_navigation_last_depth.json'
    # Internal compatibility values only; dog-only paths never use MCU or gripper.
    base['FIRMWARE']={'heartbeat_timeout_ms':1500}
    for name,value in base.items():setattr(module,name,value)
    return module
