"""Validate only the new dog-only mono/depth approach parameters."""
import math


def validate(settings, motion, debug, for_motion=False):
    if type(settings.get('enabled')) is not bool:
        raise ValueError('DOG_APPROACH.enabled must be True or False')
    if not settings['enabled']:
        return
    if 'show_live_depth' in settings and type(settings['show_live_depth']) is not bool:
        raise ValueError('DOG_APPROACH.show_live_depth must be True or False')
    if 'depth_diagnostic_file' in settings and (not isinstance(settings['depth_diagnostic_file'],str) or not settings['depth_diagnostic_file'].strip()):
        raise ValueError('DOG_APPROACH.depth_diagnostic_file must be a nonempty path')
    if 'target_class_ids' in settings:
        ids = settings['target_class_ids']
        if (not isinstance(ids, (list, tuple)) or not ids or
                any(type(value) is not int or value < 0 for value in ids) or
                len(set(ids)) != len(ids)):
            raise ValueError('DOG_APPROACH.target_class_ids must contain unique nonnegative integers')
    if 'yolo_checkpoint' in settings and (not isinstance(settings['yolo_checkpoint'], str) or not settings['yolo_checkpoint'].strip()):
        raise ValueError('DOG_APPROACH.yolo_checkpoint must be a nonempty path')
    if settings.get('camera_source') not in ('oak_mono_left','oak_rgb'):
        raise ValueError('camera_source must be oak_mono_left or oak_rgb')
    if settings.get('rgb_resolution', '360p') not in ('360p', '720p', '1080p'):
        raise ValueError('rgb_resolution must be 360p, 720p or 1080p')
    if 'model_profiles' in settings:
        profiles=settings['model_profiles']
        if (not isinstance(profiles,dict) or settings['camera_source'] not in profiles or
                any(not isinstance(value,str) or not value.strip() for value in profiles.values())):
            raise ValueError('model_profiles must provide a checkpoint path for the selected camera')
    if settings.get('mono_resolution') not in ('400p', '720p', '800p'):
        raise ValueError('mono_resolution must be 400p, 720p or 800p')
    positive = ('mono_fps', 'confirm_depth_spread_m', 'confirm_timeout_s', 'depth_sync_tolerance_s',
                'depth_min_m', 'depth_max_m', 'depth_roi_spread_m', 'max_measurement_age_s',
                'advance_speed_mps', 'advance_pulse_s', 'odometry_stop_tolerance_m', 'pause_settle_s',
                'approach_timeout_s', 'max_approach_travel_m', 'camera_depth_per_forward_meter',
                'odometry_jump_m', 'max_lateral_drift_m', 'max_yaw_drift_deg', 'max_backward_drift_m',
                'no_progress_timeout_s', 'progress_min_m')
    for key in positive:
        value = settings.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
            raise ValueError('DOG_APPROACH expects a positive finite setting: '+key)
    for key in ('depth_batch_window_s','depth_batch_outlier_floor_m','depth_batch_mad_scale','depth_batch_max_spread_m'):
        value=settings.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError('Invalid depth batch setting: '+key)
    for key,minimum in (('depth_batch_size',3),('depth_batch_min_valid',1)):
        if type(settings.get(key)) is not int or settings[key]<minimum:raise ValueError('Invalid depth batch count: '+key)
    if settings['depth_batch_min_valid']>settings['depth_batch_size']:
        raise ValueError('Minimum retained depth count cannot exceed batch size')
    for key in ('candidate_confidence', 'confirm_confidence', 'depth_min_valid_ratio', 'center_tolerance_fraction'):
        value = settings.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError('DOG_APPROACH expects a fraction in (0,1]: '+key)
    for key in ('ir_laser_intensity', 'ir_flood_intensity'):
        value = settings.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid DOG_APPROACH IR intensity: '+key)
    for key in ('candidate_image_size', 'confirm_image_size', 'confirm_samples', 'depth_min_valid_pixels'):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError('DOG_APPROACH expects a positive integer: '+key)
    if not 0 <= settings.get('depth_roi_inset', -1) < .5:
        raise ValueError('depth_roi_inset must be in [0,0.5)')
    if settings['confirm_confidence'] < settings['candidate_confidence'] or settings['confirm_image_size'] < settings['candidate_image_size']:
        raise ValueError('Confirmation must not reduce confidence or inference resolution')
    if settings['depth_sync_tolerance_s'] >= .5/settings['mono_fps']:
        raise ValueError('Depth sync tolerance must be less than half a camera period')
    if settings['depth_min_m'] >= settings['depth_max_m']:
        raise ValueError('Invalid DOG_APPROACH depth range')
    if not settings['advance_speed_mps'] <= min(debug['forward_sdk_command'], motion['BPX_MAX_VX_COMMAND']):
        raise ValueError('Approach speed must not exceed the configured search speed or SDK cap')
    timeout = settings.get('search_timeout_s')
    if timeout is not None and (type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('search_timeout_s must be positive or None')
    distance = settings.get('stop_distance_m')
    if distance is None:
        if for_motion:
            raise ValueError('Set DOG_APPROACH["stop_distance_m"] in robot_config.py before motion')
    elif (type(distance) not in (int,float) or not math.isfinite(distance) or
          not settings['depth_min_m'] < distance < settings['depth_max_m']):
        raise ValueError('stop_distance_m must fit inside the valid depth range')
