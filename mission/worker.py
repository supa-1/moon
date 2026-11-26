"""Single owner of OAK-D/YOLO; original BPX workflow is reused for a cycle."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

from .config import ROOT, load, check_firmware_configuration
from .messages import say


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


class ParentLease:
    """Parent EOF or missed heartbeat interrupts even a pending MCU transaction."""
    def __init__(self, timeout=.6, startup_timeout=None):
        self.timeout = timeout
        self.began = self.last = time.monotonic()
        self.startup_timeout = startup_timeout
        self.lost = threading.Event()
        self.closed = threading.Event()
        self.phase = 'UNREPORTED'  # Observation/display stage; never sends robot commands.
        self.reference = None
        self.motion_progress = None

    def start(self):
        def reader():
            try:
                for line in sys.stdin:
                    data = json.loads(line)
                    stamp = data['monotonic_s']
                    if data.get('lease') is not True or type(stamp) not in (int, float):
                        break
                    now = time.monotonic()
                    if not self.accept(stamp, now):
                        continue
                    if isinstance(data.get('reference'),dict):self.reference=data['reference']
                    if isinstance(data.get('motion_progress'),dict):self.motion_progress=data['motion_progress']
                    phase = data.get('phase')
                    if isinstance(phase, str) and phase in (
                            'PREVIEW_ONLY', 'WAIT_READY', 'STAND', 'WALK_READY', 'WALK',
                            'STOP', 'RELEASE', 'SIT', 'SETTLE', 'DONE', 'FAULT', 'PREPARE', 'GRASP',
                            'SEARCH_STOP','PRECISION','FREEZE_VISION','APPROACH','APPROACH_BRAKE','FINAL_STOP'):
                        self.phase = phase
            except (ValueError, KeyError, TypeError):
                pass
            finally:
                self.lost.set()

        def watch():
            while not self.closed.wait(.05):
                if self.expired():
                    self.lost.set()
                    emit('error', error='parent lease lost', startup=self.startup_timeout is not None, heartbeat_age_s=time.monotonic()-self.last)
                    os.kill(os.getpid(), signal.SIGINT)
                    return

        threading.Thread(target=reader, daemon=True).start()
        threading.Thread(target=watch, daemon=True).start()
        return self

    def accept(self, stamp, now):
        if not 0 <= now-stamp <= self.timeout:
            return False
        self.last = now
        return True

    def expired(self):
        now=time.monotonic()
        return self.lost.is_set() or (now-self.began > self.startup_timeout if self.startup_timeout is not None else now-self.last > self.timeout)

    def activate(self):
        # Drain old startup heartbeats; require a fresh one before announcing ready.
        deadline=time.monotonic()+self.timeout
        while not self.lost.is_set() and time.monotonic()-self.last > self.timeout:
            if time.monotonic()>=deadline:
                raise RuntimeError('No fresh parent heartbeat after RGB startup')
            time.sleep(.01)
        if self.expired():
            raise RuntimeError('Parent lease lost during RGB startup')
        self.startup_timeout=None
        self.check()

    def check(self):
        if self.expired():
            raise RuntimeError('Mission heartbeat lost; arm cycle cancelled')


def preview(config, lease):
    from .rgb_vision import RgbVision
    if config.get('dog_approach',{}).get('enabled'):
        from .night_vision import NightVision
        vision=NightVision(config)
    else:vision=RgbVision(config)
    try:
        vision.start()
        vision.phase = 'PREHEAT'
        say('首帧预热','开始','完成取图和YOLO推理后才允许请求起身')
        if hasattr(vision,'warmup'):vision.warmup()
        else:vision.observe()
        vision.reset_trigger()
        lease.activate()
        say('首帧预热','通过','首帧处理完成，预热结果不计入行走检测')
        emit('ready')
        while True:
            lease.check()
            vision.phase = getattr(lease, 'phase', 'UNREPORTED')
            vision.reference=getattr(lease,'reference',None)
            vision.motion_progress=getattr(lease,'motion_progress',None)
            observation = vision.observe()
            if observation is not None:
                emit(getattr(vision,'event_type','target'), observation=observation)
            else:
                emit('no_target')
    finally:
        vision.close()


def cycle(config, lease):
    say('测距抓取任务','开始','现在才启动 RGB-D；沿用原抓取和回位流程')
    if config.get('mode') == 'debug_detect_sit':
        raise RuntimeError('Dog-only mode prohibits arm cycles')
    check_firmware_configuration(config)
    # Use the supplied, matched implementation for offsets, gripper timing,
    # UART frames, inverse kinematics, basket waypoints and reference return.
    from bpx_bridge import __main__ as original
    from bpx_bridge.client import RobotClient
    argv = ['run', '--execute', '--port', config['arm_port'], '--gripper',
            '--gripper-port', config['gripper_port'], '--config', config['vision_config'],
            '--device', config['device'], '--segmentation', config['segmentation'],
            '--class-id', str(config['class_id']), '--stable-samples', str(config['grasp_stable_samples']),
            '--confidence', str(config['trigger_confidence']),
            '--stability-mm', str(config['grasp_stability_mm']),
            '--max-age-ms', str(config['grasp_max_age_ms']),
            '--target-timeout', str(config['target_timeout_s']),
            '--motion-timeout', str(config['motion_timeout_s'])]
    claw = config['gripper']
    for flag, key in (('--gripper-id', 'servo_id'), ('--gripper-open', 'open_position'),
                      ('--gripper-close', 'close_position'), ('--gripper-move-ms', 'move_ms'),
                      ('--gripper-close-delay', 'close_delay_s'), ('--gripper-repeat-ms', 'repeat_ms'),
                      ('--return-after', 'return_after_s')):
        argv.extend([flag, str(claw[key])])
    if claw['feedback']:
        argv.append('--gripper-feedback')
    if config['basket']:
        argv.append('--basket')
    lease.check()
    result = original.main(argv)
    lease.check()
    if result != 0:
        raise RuntimeError('Original arm workflow failed; navigation remains held')
    # Only query once the original workflow has closed its exclusive USB link.
    with RobotClient(config['arm_port']) as client:
        status = client.status()
        if status.state != 'STANDBY' or status.fault != 'NONE':
            raise RuntimeError('Arm did not finish in healthy STANDBY')
        emit('complete', state=status.state, fault=status.fault,
             object_capture_verified=False, arrival_measured=False)
        say('测距抓取任务','通过','已返回健康 STANDBY；时序完成不等于实测抓住物体')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preview', 'cycle'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.mode == 'cycle' and not args.execute:
        parser.error('cycle requires --execute')
    sys.path.insert(0, str(ROOT/'arm/jetson'))
    config = load(args.config)
    if os.environ.get('BPX_VISION_TRACE') == '1':
        config['vision_trace']=True
        import faulthandler
        faulthandler.enable()
        faulthandler.dump_traceback_later(10,repeat=True)
    lease = ParentLease(config['worker_lease_s'], config['startup_timeout_s'] if args.mode == 'preview' else None).start()
    try:
        (preview if args.mode == 'preview' else cycle)(config, lease)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        say(args.mode,'失败',str(exc))
        emit('error', error=str(exc))
        return 1
    finally:
        lease.closed.set()


if __name__ == '__main__':
    raise SystemExit(main())
