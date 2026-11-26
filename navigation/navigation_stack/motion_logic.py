"""Offline input gate: legacy forward mapping and continuous unitless yaw."""
from __future__ import annotations

import json
import math

from motion_command import YawCommandMapper


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class IntentGate:
    def __init__(self, config, session, scale):
        self.config, self.session, self.scale = config, session, scale
        for key in ('INTENT_RECEIPT_TIMEOUT_S', 'INTENT_STAMP_TIMEOUT_S',
                    'NAV_MAX_VX_MPS', 'NAV_MAX_REVERSE_VX_MPS', 'NAV_MAX_WZ_RPS',
                    'COMMAND_RATE_HZ'):
            value = getattr(config, key)
            if not number(value) or value <= 0:
                raise ValueError('invalid_config:' + key)
        if (type(config.REQUIRED_VALID_FRAMES) is not int or
                config.REQUIRED_VALID_FRAMES < 1):
            raise ValueError('invalid_config:REQUIRED_VALID_FRAMES')
        for lo, hi in (('BPX_MIN_VX_COMMAND', 'BPX_MAX_VX_COMMAND'),
                       ('BPX_MIN_WZ_COMMAND', 'BPX_MAX_WZ_COMMAND')):
            if not all(number(getattr(config, key)) for key in (lo, hi)):
                raise ValueError('invalid_config:' + lo)
            if not 0 <= getattr(config, lo) <= getattr(config, hi):
                raise ValueError('invalid_config:' + lo)
        self.yaw_mapper = YawCommandMapper(config.NAV_MAX_WZ_RPS, config.BPX_MAX_WZ_COMMAND,
            getattr(config, 'NAV_YAW_DEADBAND_ENTER_RPS', .012),
            getattr(config, 'NAV_YAW_DEADBAND_EXIT_RPS', .006))
        self.last = None
        self.last_receipt = None
        self.last_key = None
        self.good_frames = 0
        self.reason = 'waiting_for_intent'
        self.minimum_stamp = None
        self.last_diagnostic = {}
        self.diagnostic_receipt = None

    def invalidate(self, reason):
        self.last = None
        self.good_frames = 0
        self.reason = str(reason)
        self.yaw_mapper.reset()

    def clear_after_stand(self, wall=None):
        self.invalidate('waiting_for_fresh_intent_after_stand')
        self.last_receipt = None
        self.minimum_stamp = wall

    def ingest(self, payload, wall, monotonic):
        try:
            envelope = json.loads(payload)
            if not isinstance(envelope, dict):
                raise ValueError('invalid_relay_envelope')
            if envelope.get('session') != self.session:
                return False  # Other/old relay instances cannot refresh this session.
            if envelope.get('schema') != 'motion-relay-v1':
                raise ValueError('invalid_relay_schema')
            if type(envelope.get('publisher_count')) is not int or envelope['publisher_count'] != 1:
                raise ValueError('need_exactly_one_intent_publisher')
            data = envelope.get('intent')
            if not isinstance(data, dict):
                raise ValueError(str(envelope.get('reason', 'invalid_intent_json')))
            if data.get('schema') != 'navi-intent-v1' or data.get('frame_id') != 'base_link':
                raise ValueError('unexpected_schema_or_frame')
            # Context from a rejected intent is diagnostic only. It does not
            # refresh a valid command's receipt, sequence or ready-frame lease.
            self.last_diagnostic = {
                'planner_state': str(data.get('planner_state', ''))[:160],
                'planner_reason': str(data.get('planner_reason', ''))[:240],
                'intent_plan_age_s': data.get('plan_age_s') if number(data.get('plan_age_s')) else None,
                'intent_pose_age_s': data.get('pose_age_s') if number(data.get('pose_age_s')) else None,
                'diagnostic_intent_stamp_s': data.get('stamp_s') if number(data.get('stamp_s')) else None,
            }
            self.diagnostic_receipt = monotonic
            if data.get('valid') is not True or data.get('paused') is not False:
                raise ValueError(str(data.get('reason', 'intent_invalid')))
            stamp = data.get('stamp_s')
            if not number(stamp) or stamp <= 0 or not number(wall):
                raise ValueError('invalid_intent_stamp')
            if not -.05 <= wall - stamp <= self.config.INTENT_STAMP_TIMEOUT_S:
                raise ValueError('intent_stamp_stale_or_future')
            if self.minimum_stamp is not None and stamp <= self.minimum_stamp:
                raise ValueError('discarding_intent_from_before_stand')
            sequence = data.get('sequence')
            if type(sequence) is not int or sequence < 0:
                raise ValueError('invalid_intent_sequence')
            key = (stamp, sequence)
            if key == self.last_key:
                return False  # Replayed datagrams do not count as fresh frames.
            if self.last_key is not None and stamp < self.last_key[0]:
                raise ValueError('intent_stamp_regressed')
            vx, vy, wz = (data.get(k) for k in ('vx_mps', 'vy_mps', 'wz_rps'))
            if not all(number(value) for value in (vx, vy, wz)):
                raise ValueError('nonfinite_velocity')
            if not -self.config.NAV_MAX_REVERSE_VX_MPS - 1e-6 <= vx <= self.config.NAV_MAX_VX_MPS + 1e-6:
                raise ValueError('unsupported_linear_velocity_use_connected_navigation_profile')
            if abs(vy) > 1e-6 or abs(wz) > self.config.NAV_MAX_WZ_RPS + 1e-6:
                raise ValueError('unsupported_lateral_or_yaw_velocity')
            direction = data.get('relative_direction_deg')
            if direction is not None and not number(direction):
                raise ValueError('invalid_relative_direction')
            if (self.last_receipt is None or
                    monotonic - self.last_receipt > self.config.INTENT_RECEIPT_TIMEOUT_S or
                    (self.last_key is not None and sequence < self.last_key[1])):
                self.good_frames = 0
            self.last, self.last_receipt, self.last_key = data, monotonic, key
            self.good_frames += 1
            self.reason = str(data.get('reason', 'valid_intent'))
            return True
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.invalidate(str(exc))
            return False

    def sample(self, wall, monotonic):
        if self.last is not None:
            if monotonic - self.last_receipt > self.config.INTENT_RECEIPT_TIMEOUT_S:
                self.invalidate('intent_receipt_timeout')
            elif not -.05 <= wall - self.last['stamp_s'] <= self.config.INTENT_STAMP_TIMEOUT_S:
                self.invalidate('intent_stamp_stale_or_future')
        ready = self.last is not None and self.good_frames >= self.config.REQUIRED_VALID_FRAMES
        result = dict(ready=ready, reason=self.reason, consecutive_valid_frames=self.good_frames,
                      requested_vx_mps=0., requested_wz_rps=0., sdk_forward=0., sdk_yaw=0.,
                      relative_direction_deg=None)
        result.update(self.last_diagnostic)
        result['diagnostic_receipt_age_s'] = (max(0., monotonic-self.diagnostic_receipt)
            if self.diagnostic_receipt is not None else None)
        if self.last is not None:
            result.update(requested_vx_mps=self.last['vx_mps'],
                          requested_wz_rps=self.last['wz_rps'],
                          relative_direction_deg=self.last.get('relative_direction_deg'))
            if not ready:
                result['reason'] = 'waiting_for_consecutive_valid_intents'
        if ready:
            vx, wz = self.last['vx_mps'], self.last['wz_rps']
            limit = self.config.NAV_MAX_REVERSE_VX_MPS if vx < 0 else self.config.NAV_MAX_VX_MPS
            result['sdk_forward'] = self.scale(vx, limit, self.config.BPX_MIN_VX_COMMAND,
                                               self.config.BPX_MAX_VX_COMMAND)
            turn_first = self.config.TURN_FIRST and abs(wz) > self.config.TURN_COMMAND_EPSILON_RPS
            in_place = vx == 0. or turn_first or self.last.get('motion_mode') == 'turn_in_place'
            result['sdk_yaw'] = self.yaw_mapper.map(wz, apply_deadband=not in_place)
            if turn_first:
                result['sdk_forward'] = 0.
        else:
            self.yaw_mapper.reset()
        result.update(self.yaw_mapper.diagnostics())
        return result
