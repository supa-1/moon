"""One user-editable parameter file; adapter files are generated automatically."""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def absolute(value):
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else ROOT/path)


def master(path=None):
    path = Path(path or ROOT/'robot_config.py').resolve()
    spec = importlib.util.spec_from_file_location('_bpx_user_config', path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec'), module.__dict__)
    if module.MODE == 'cube_walk':
        from .cube_walk_profile import adapt
        module = adapt(module)
    if module.MODE == 'arm_navigation':
        return module
    # 1.0.10: 3 is sit-in-progress, 0 is lying-down completion.
    module.DEBUG=dict(module.DEBUG,sitting_state=0,walking_state=6)
    module.DOG_APPROACH = dict(getattr(module, 'DOG_APPROACH', {'enabled': False}))
    from .approach_config import validate
    validate(module.DOG_APPROACH, module.MOTION, module.DEBUG)
    if module.DOG_APPROACH['enabled'] and module.MODE != 'debug_detect_sit':
        raise ValueError('DOG_APPROACH requires dog-only debug_detect_sit mode')
    module.PREVIEW_UI = dict(getattr(module, 'PREVIEW_UI', {'enabled': False}))
    ui = module.PREVIEW_UI
    if type(ui.get('enabled')) is not bool:
        raise ValueError('PREVIEW_UI.enabled must be True or False')
    if ui['enabled']:
        if ui.get('image_format','jpeg') not in ('bmp','png','jpeg'):
            raise ValueError('PREVIEW_UI.image_format must be bmp, png or jpeg')
        if ui.get('host') != '127.0.0.1':
            raise ValueError('PREVIEW_UI.host must be 127.0.0.1')
        if type(ui.get('port')) is not int or not 1024 <= ui['port'] <= 65535:
            raise ValueError('PREVIEW_UI.port must be an integer in 1024..65535')
        for key, low, high in (('fps', 1, 15), ('jpeg_quality', 30, 95)):
            value = ui.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError('Invalid PREVIEW_UI setting: '+key)
    if module.MODE not in ('normal', 'debug_grasp', 'debug_detect_sit'):
        raise ValueError('MODE must be normal, debug_grasp or debug_detect_sit')
    for group in (module.TASK, module.DEBUG):
        for key, value in group.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError('Nonfinite configuration: '+key)
    for key in ('tick_s', 'settle_s', 'stop_timeout_s', 'cycle_timeout_s', 'target_timeout_s',
                'motion_timeout_s', 'worker_lease_s', 'status_timeout_s', 'trigger_max_age_s',
                'vision_stall_timeout_s', 'max_stationary_speed_mps', 'max_stationary_yaw_rate_rps'):
        if type(module.TASK[key]) not in (int, float) or module.TASK[key] <= 0:
            raise ValueError('Expected positive TASK setting: '+key)
    if type(module.TASK['max_cycles']) is not int or module.TASK['max_cycles'] < 1:
        raise ValueError('max_cycles must be a positive integer')
    if not 0 < module.DEBUG['forward_sdk_command'] <= module.MOTION['BPX_MAX_VX_COMMAND']:
        raise ValueError('Debug forward command must be positive and within the SDK cap')
    if module.PATHS['arm_port'] == module.PATHS['gripper_port']:
        raise ValueError('Arm USB and gripper UART must differ')
    if not module.TASK['tick_s']*3 < module.TASK['status_timeout_s'] < module.TASK['worker_lease_s'] < module.FIRMWARE['heartbeat_timeout_ms']*.001:
        raise ValueError('Require tick_s*3 < status_timeout_s < worker_lease_s < firmware heartbeat timeout')
    if not 1024 <= module.TASK['interlock_port'] <= 65535 or module.TASK['interlock_port'] in (28741,28742):
        raise ValueError('Invalid task interlock port')
    if module.MODE=='debug_detect_sit' and (type(module.DEBUG['max_forward_s']) not in (int,float) or not 0<module.DEBUG['max_forward_s']<=10):
        raise ValueError('Dog-only forward duration must be in (0,10] seconds')
    if type(module.TASK['trigger_samples']) is not int or module.TASK['trigger_samples']<1 or not 0<module.TASK['trigger_confidence']<=1:
        raise ValueError('Invalid cube trigger samples/confidence')
    for key in ('max_forward_s', 'stand_timeout_s', 'sit_timeout_s', 'sit_settle_s', 'posture_request_interval_s'):
        if module.DEBUG[key] <= 0:
            raise ValueError('Expected positive DEBUG setting: '+key)
    return module


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.%s.tmp' % os.getpid())
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def atomic_yaml(path, value):
    """Emit block YAML mappings; ROS and the FAST-LIO validator need this format.

    Scalars and sequences use JSON syntax, which YAML accepts, without needing
    PyYAML installed in the SDK interpreter.
    """
    import re
    def lines(mapping, indent=0):
        for key, item in mapping.items():
            key=str(key)
            name=key if re.fullmatch(r'[A-Za-z0-9_.-]+',key) else json.dumps(key,ensure_ascii=False)
            prefix=' '*indent+name+':'
            if isinstance(item,dict) and item:
                yield prefix
                yield from lines(item,indent+2)
            else:
                yield prefix+' '+json.dumps(item,ensure_ascii=False,allow_nan=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.%s.tmp'%os.getpid())
    temporary.write_text('\n'.join(lines(value))+'\n',encoding='utf-8')
    os.replace(temporary,path)


def load(path=None):
    module = master(path)
    vision = dict(module.VISION)
    legacy_class_id = vision['target_class_id']
    if module.DOG_APPROACH.get('enabled') and module.DOG_APPROACH.get('yolo_checkpoint'):
        profiles=module.DOG_APPROACH.get('model_profiles',{})
        vision['yolo_checkpoint'] = profiles.get(module.DOG_APPROACH['camera_source'],module.DOG_APPROACH['yolo_checkpoint'])
        vision['target_class_id'] = None  # NightVision applies the configured class list.
    for key in ('calibration_path', 'yolo_checkpoint', 'sam2_checkpoint'):
        if vision.get(key):
            vision[key] = absolute(vision[key])
    generated = ROOT/'.generated'
    atomic_json(generated/'vision.json', vision)
    config = dict(module.TASK, **module.VISION_RUNTIME)
    config.update(mode=module.MODE, class_id=legacy_class_id,
                  vision_config=str(generated/'vision.json'),
                  vision_python=str(Path(module.PATHS['vision_python']).expanduser()),
                  arm_port=module.PATHS['arm_port'], gripper_port=module.PATHS['gripper_port'],
                  debug=dict(module.DEBUG), gripper=dict(module.GRIPPER),
                  preview_ui=dict(module.PREVIEW_UI),
                  dog_approach=dict(module.DOG_APPROACH),
                  firmware=dict(module.FIRMWARE), robot_backend=absolute(module.PATHS['robot_backend']))
    config.update(release_repeat=module.MOTION['RELEASE_CONTROL_REPEAT'],
                  release_interval_s=module.MOTION['RELEASE_CONTROL_INTERVAL_S'],
                  release_settle_s=module.MOTION['RELEASE_CONTROL_SETTLE_S'])
    config['motion_overrides']=dict(module.MOTION,SDK_VELOCITY_SI=True)
    return config


def motion_overrides():
    module = master()
    result = dict(module.MOTION,SDK_VELOCITY_SI=True)
    result['BPX_SDK_ROOT'] = Path(absolute(module.PATHS['sdk_root']))
    return result


def export_navigation():
    module = master()
    folder = ROOT/'.generated'
    for mode, data in module.NAVIGATION['profiles'].items():
        atomic_yaml(folder/('continuous_'+mode+'.yaml'), data)
    atomic_json(folder/'runtime_budget.json', module.NAVIGATION['runtime_budget'])
    atomic_yaml(folder/'fastlio.yaml', module.NAVIGATION['fastlio'])
    return folder


def check_firmware_configuration(config):
    shipped = json.loads((ROOT/'evidence/firmware_parameters_shipped.json').read_text(encoding='utf-8'))
    if config['firmware'] != shipped:
        record_path=ROOT/'.generated/firmware_build_record.json'
        if record_path.is_file():
            from .firmware_config import source_hashes
            import hashlib
            record=json.loads(record_path.read_text(encoding='utf-8'))
            hex_path=Path(record['hex_path'])
            if (record.get('parameters')==config['firmware'] and
                    record.get('source_sha256')==source_hashes() and hex_path.is_file() and
                    record.get('hex_sha256')==hashlib.sha256(hex_path.read_bytes()).hexdigest()):
                return
        raise RuntimeError('FIRMWARE settings differ from the supplied HEX. Apply, rebuild, flash, '
                           'then record-firmware --hex the-matching.hex. Editing Jetson configuration does not update STM32.')
