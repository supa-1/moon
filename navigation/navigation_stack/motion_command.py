"""Unitless BPX yaw mapping and send-time shaping; no SDK or ROS dependency."""
from __future__ import annotations

import math


def finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class YawCommandMapper:
    """Continuous signed yaw mapping with a small Schmitt deadband.

    SDK commands are not radians/second. The configured maximum is a unitless
    command cap; the old minimum command floor is deliberately not applied.
    Repeating a sample does not integrate or change a previously sampled value.
    """
    policy = 'continuous-yaw-deadband-v1'

    def __init__(self, nav_max_wz, sdk_max_yaw, enter_rps=.012, exit_rps=.006):
        values = (nav_max_wz, sdk_max_yaw, enter_rps, exit_rps)
        if not all(finite_number(value) for value in values):
            raise ValueError('invalid_yaw_mapping_config:nonfinite')
        if not (nav_max_wz > 0 and sdk_max_yaw >= 0 and
                0 <= exit_rps < enter_rps <= nav_max_wz):
            raise ValueError('invalid_yaw_mapping_config:limits_or_deadband')
        self.nav_max_wz = float(nav_max_wz)
        self.sdk_max_yaw = float(sdk_max_yaw)
        self.enter_rps = float(enter_rps)
        self.exit_rps = float(exit_rps)
        self.active = False
        self.deadband_applied = False

    def reset(self):
        self.active = False
        self.deadband_applied = False

    def map(self, requested_wz, apply_deadband=True):
        if not finite_number(requested_wz) or requested_wz == 0.:
            self.reset()
            return 0.
        magnitude = abs(requested_wz)
        if not apply_deadband:
            # Fine in-place alignment must still be able to reach its angular
            # tolerance. Only translating steering corrections use deadband.
            self.reset()
            return math.copysign(self.sdk_max_yaw * min(1., magnitude / self.nav_max_wz),
                                 requested_wz)
        self.deadband_applied = True
        if self.active:
            if magnitude <= self.exit_rps:
                self.active = False
        elif magnitude >= self.enter_rps:
            self.active = True
        if not self.active:
            return 0.
        return math.copysign(self.sdk_max_yaw * min(1., magnitude / self.nav_max_wz),
                             requested_wz)

    def diagnostics(self):
        return dict(yaw_mapping_policy=self.policy,
                    yaw_mapping_nav_max_wz_rps=self.nav_max_wz,
                    yaw_mapping_max_sdk_command=self.sdk_max_yaw,
                    yaw_deadband_enter_rps=self.enter_rps,
                    yaw_deadband_exit_rps=self.exit_rps,
                    yaw_deadband_active=self.active,
                    yaw_deadband_applied=self.deadband_applied,
                    yaw_sdk_values_are_physical_units=False)


class CommandShaper:
    """Limit yaw command changes at the actual send point, never in sampling.

    Forward commands pass through while tracking. Leaving an actual pure-turn
    output first sends zero on both axes, so the previous turn's yaw slew cannot
    accompany the first translation. This is command sequencing, not proof that
    physical rotation has settled. A zero yaw request, disable, or invalid input
    stops immediately. Reversal crosses an explicit zero-output step before
    building the other sign. A long scheduler gap cannot accumulate more than
    max_dt_s of ramp credit.
    """
    policy = 'bounded-yaw-slew-v2-turn-transition'

    def __init__(self, yaw_slew_per_s=.8, max_dt_s=.1):
        if (not all(finite_number(v) and v > 0 for v in (yaw_slew_per_s, max_dt_s))
                or not math.isfinite(float(yaw_slew_per_s) * float(max_dt_s))):
            raise ValueError('invalid_yaw_shaper_config')
        self.yaw_slew_per_s = float(yaw_slew_per_s)
        self.max_dt_s = float(max_dt_s)
        self.forward = 0.
        self.yaw = 0.
        self.last_time = None
        self.reason = 'not_started'

    def update(self, forward, yaw, now, enabled=True):
        valid_time = finite_number(now)
        if (enabled is not True or not valid_time or
                not finite_number(forward) or not finite_number(yaw)):
            self.forward = 0.
            self.yaw = 0.
            self.last_time = float(now) if valid_time else None
            self.reason = 'disabled' if enabled is not True else 'invalid_input'
            return 0., 0.
        now = float(now)
        if self.last_time is not None and now < self.last_time:
            self.forward = 0.
            self.yaw = 0.
            self.last_time = now
            self.reason = 'clock_regressed'
            return 0., 0.
        dt = 0. if self.last_time is None else min(now - self.last_time, self.max_dt_s)
        self.last_time = now
        if forward != 0. and self.forward == 0. and self.yaw != 0.:
            # The prior turn can still be near the SDK yaw cap when a newly
            # aligned route asks for forward plus a small steering correction.
            # Decelerating that old yaw with forward enabled cuts a different
            # arc from the new request. Clear it at a zero-translation boundary;
            # the next send ramps only the new request from zero.
            self.yaw = 0.
            self.reason = 'turn_to_translation_zero_step'
            return 0., 0.
        if yaw == 0.:
            self.yaw = 0.
            self.reason = 'zero_requested'
        elif self.yaw != 0. and ((self.yaw > 0.) != (yaw > 0.)):
            self.yaw = 0.
            self.reason = 'reversal_zero_step'
        else:
            delta = self.yaw_slew_per_s * dt
            self.yaw += max(-delta, min(delta, yaw - self.yaw))
            self.reason = 'at_target' if self.yaw == yaw else 'slew_limited'
        self.forward = float(forward)
        return self.forward, self.yaw

    def diagnostics(self):
        return dict(yaw_shaping_policy=self.policy,
                    yaw_slew_sdk_units_per_s=self.yaw_slew_per_s,
                    yaw_slew_max_dt_s=self.max_dt_s,
                    yaw_shaper_reason=self.reason,
                    forward_shaped_sdk_command=self.forward,
                    yaw_shaped_sdk_command=self.yaw)
