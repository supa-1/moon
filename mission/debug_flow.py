"""Testable debug state machine. Imports no ROS, SDK, camera or arm driver."""
from __future__ import annotations
import math


class PoseStability:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.previous = self.anchor = self.since = self.last_progress = None

    def update(self, telemetry, now, duration):
        try:
            if telemetry.get('pose_fresh') is not True:
                raise ValueError('No fresh pose')
            position = tuple(telemetry['pose']['position'])
            quaternion = tuple(telemetry['pose']['orientation_xyzw'])
            stamp = telemetry['pose_stamp_ms']
            if (len(position) != 3 or len(quaternion) != 4 or
                    not all(type(v) in (int,float) and math.isfinite(v) for v in (*position,*quaternion,stamp))):
                raise ValueError('Bad pose')
            length = math.hypot(*quaternion)
            if length < 1e-9:
                raise ValueError('Bad quaternion')
            quaternion = tuple(v/length for v in quaternion)
            def angle(a,b):
                return 2*math.acos(min(1.,abs(sum(x*y for x,y in zip(a,b)))))
            if self.previous:
                old_stamp, old_position, old_q, old_now = self.previous
                if stamp == old_stamp:
                    return self.fresh(now,duration)
                dt = (stamp-old_stamp)*.001
                if dt <= 0 or now-old_now > self.config['status_timeout_s']:
                    raise ValueError('Interrupted pose progress')
                if (math.dist(position,old_position)/dt > self.config['max_stationary_speed_mps'] or
                        angle(quaternion,old_q)/dt > self.config['max_stationary_yaw_rate_rps'] or
                        math.dist(position,self.anchor[0]) > self.config['max_stationary_displacement_m'] or
                        angle(quaternion,self.anchor[1]) > math.radians(self.config['max_stationary_rotation_deg'])):
                    self.since = self.anchor = None
            if self.since is None:
                self.since, self.anchor = now,(position,quaternion)
            self.previous = stamp,position,quaternion,now
            self.last_progress = now
            return self.fresh(now,duration)
        except (KeyError,TypeError,ValueError,OverflowError):
            self.reset()
            return False

    def fresh(self,now,duration):
        return (self.since is not None and self.last_progress is not None and
                now-self.since >= duration and 0 <= now-self.last_progress <= self.config['status_timeout_s'])


class DebugMachine:
    def __init__(self, config, now=0.):
        self.config = config
        self.debug = config['debug']
        self.phase, self.reason, self.since = 'WAIT_READY','waiting for RGB model and fresh robot feedback',now
        self.last_posture = float('-inf')
        self.proof = PoseStability(config)
        self.release_count = 0
        self.outcome = None

    def change(self,phase,now,reason):
        self.phase,self.since,self.reason = phase,now,reason
        self.proof.reset()
        self.last_posture = float('-inf')

    def fail(self,now,reason):
        self.change('FAULT',now,reason)
        return ['zero','release','cancel_worker']

    def tick(self,now,telemetry,*,preview_ready=False,vision_alive=True,target=False,
             preview_closed=False,arm_done=False,arm_failed=False):
        cfg,debug = self.config,self.debug
        phase = self.phase
        if phase in ('DONE','FAULT'):
            return []
        if phase == 'WAIT_READY':
            if now-self.since > cfg['startup_timeout_s']:
                return self.fail(now,'RGB startup or robot feedback timed out')
            if preview_ready and telemetry.get('fresh'):
                self.change('STAND',now,'request stand, without zero-position calibration')
            return []
        if telemetry.get('hard_estop') == 1:
            return self.fail(now,'hard estop pressed; no movement permitted')
        if telemetry.get('fresh') is not True:
            return self.fail(now,'robot feedback lost')
        state = telemetry.get('state')
        if phase in ('STAND','WALK_READY','WALK') and not vision_alive:
            return self.fail(now,'RGB vision stopped responding')
        if phase == 'STAND':
            if state == debug['walking_state']:
                self.change('WALK_READY',now,'enable walking with zero velocity; wait for fresh odometry')
                return ['enable']
            if now-self.since > debug['stand_timeout_s']:
                return self.fail(now,'standing not confirmed')
            if state not in (0,1,3,debug['walking_state']):
                return self.fail(now,'unexpected posture while standing')
            if now-self.last_posture >= debug['posture_request_interval_s']:
                self.last_posture = now
                return ['stand']
        elif phase == 'WALK_READY':
            if state != debug['walking_state']:
                return self.fail(now,'walking activation posture lost')
            if target and telemetry.get('pose_fresh'):
                self.outcome='cube_detected'
                self.change('STOP',now,'cube detected before forward command; stop immediately')
                return ['zero']
            if cfg.get('mode')=='debug_detect_sit' and telemetry.get('control_mode') not in (None,2):
                if now-self.since>debug['stand_timeout_s']:return self.fail(now,'navigator control mode not confirmed')
                return ['zero']
            if telemetry.get('pose_fresh'):
                self.change('WALK',now,'RGB recognition only; depth ranging is not running')
            elif now-self.since > debug['stand_timeout_s']:
                return self.fail(now,'no fresh odometry after enabling walk; forward movement blocked')
            return ['zero']
        elif phase == 'WALK':
            if state != debug['walking_state'] or not telemetry.get('pose_fresh'):
                return self.fail(now,'walking posture or pose feedback lost')
            if cfg.get('mode')=='debug_detect_sit' and telemetry.get('control_mode') not in (None,2):
                return self.fail(now,'walking control mode changed')
            if target:
                self.outcome='cube_detected'
                self.change('STOP',now,'target detected; send zero before sitting')
                return ['zero']
            if now-self.since >= debug['max_forward_s']:
                if cfg.get('mode')=='debug_detect_sit':
                    self.outcome='time_limit'
                    self.change('STOP',now,'forward time budget exhausted; zero now, then release and sit')
                    return ['zero']
                return self.fail(now,'no target before configured forward timeout')
            return ['forward']
        elif phase == 'STOP':
            if state != debug['walking_state']:
                return self.fail(now,'unexpected posture before measured stop')
            if now-self.since > cfg['stop_timeout_s']:
                return self.fail(now,'measured stop not confirmed')
            if self.proof.update(telemetry,now,cfg['settle_s']):
                self.change('RELEASE',now,'release velocity control before sit request')
                self.release_count = 0
            return ['zero']
        elif phase == 'RELEASE':
            if state != debug['walking_state']:
                return self.fail(now,'unexpected posture while releasing velocity control')
            if self.release_count < cfg['release_repeat']:
                if now-self.last_posture >= cfg['release_interval_s']:
                    self.release_count += 1
                    self.last_posture = now
                    return ['release']
            elif now-self.last_posture >= cfg['release_settle_s']:
                self.change('SIT',now,'request sit after velocity control is released')
        elif phase == 'SIT':
            if state == debug['sitting_state']:
                self.change('SETTLE',now,'sitting state received; wait for measured pose stability')
            elif now-self.since > debug['sit_timeout_s']:
                return self.fail(now,'sitting not confirmed; arm will not start')
            elif state != 3 and now-self.last_posture >= debug['posture_request_interval_s']:
                self.last_posture = now
                return ['sit']
        elif phase in ('SETTLE','PREPARE','GRASP'):
            if state != debug['sitting_state']:
                return self.fail(now,'sitting posture lost; cancel arm')
            if phase=='SETTLE' and cfg.get('mode')=='debug_detect_sit':
                # State 0 is completion; leg odometry may stop while lying down.
                # Fresh motion-state timestamp progress remains mandatory above.
                if now-self.since>=debug['sit_settle_s']:
                    self.change('DONE',now,'lying down complete(state=0), fresh state held; arm disabled; cause='+str(self.outcome))
                    return ['close_preview']
                return []
            stable = self.proof.update(telemetry,now,debug['sit_settle_s'])
            if phase == 'SETTLE':
                if now-self.since > cfg['stop_timeout_s']:
                    return self.fail(now,'sitting stability not confirmed')
                if stable and cfg.get('mode') == 'debug_detect_sit':
                    self.change('DONE',now,'stopped, released and lying down confirmed; arm disabled; cause='+str(self.outcome))
                    return ['close_preview']
                if stable:
                    # Preserve the measured stability history while camera ownership changes.
                    self.phase,self.since,self.reason = 'PREPARE',now,'close RGB camera before RGB-D grasp'
                    return ['close_preview']
            elif phase == 'PREPARE':
                if now-self.since > cfg['stop_timeout_s']:
                    return self.fail(now,'RGB camera did not close')
                if not stable:
                    return self.fail(now,'body moved before entering grasp mode')
                if preview_closed:
                    self.phase,self.since,self.reason = 'GRASP',now,'now start RGB-D ranging and original grasp'
                    return ['start_arm']
            else:
                if not stable or arm_failed:
                    return self.fail(now,'arm failure or stationary proof lost')
                if now-self.since > cfg['cycle_timeout_s']:
                    return self.fail(now,'arm cycle timed out')
                if arm_done:
                    self.change('DONE',now,'arm returned to STANDBY; dog remains sitting')
        return []
