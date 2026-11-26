"""Course-only envelope check, leaving the original 26-field publisher intact."""
import math

from .intent_core import IntentEngine, finite_number
from navi_intent_core.exploration.course_mission import course_point_allowed


class GuardedIntentEngine(IntentEngine):
    def __init__(self, config, guard):
        super().__init__(config)
        self.guard = guard

    def sample(self, now, monotonic_now, pose=None, pose_error=None):
        record = super().sample(now, monotonic_now, pose, pose_error)
        if not record['valid']:
            return record
        decision = self.decision or {}
        anchor = decision.get('course_anchor_xy_yaw')
        width = decision.get('course_width_m')
        stand_off = decision.get('course_terminal_standoff_m')
        mirror = decision.get('course_mirror_lateral', False)
        if (not isinstance(anchor, (list, tuple)) or len(anchor) != 3
                or not all(finite_number(v) for v in anchor)
                or not finite_number(width) or width <= 2*self.guard.radius_m
                or not finite_number(stand_off) or stand_off < self.guard.radius_m
                or type(mirror) is not bool):
            reason = 'waiting_for_valid_course_boundary'
        else:
            allowed = lambda x, y: course_point_allowed(x, y, anchor,
                width_m=width, terminal_standoff_m=stand_off,
                margin_m=self.guard.radius_m, mirror_lateral=mirror)
            reason = self.guard.check(record, pose, now, extra_allowed=allowed)
            # A safe stationary alignment can resolve an unsafe forward arc.
            # Recheck the entire footprint; never rotate an already blocked body.
            if (reason in ('motion_arc_not_known_free', 'motion_arc_outside_map',
                           'motion_outside_allowed_region')
                    and record['vx_mps'] > 0. and abs(record['wz_rps']) > 1.e-9):
                turn = dict(record, vx_mps=0., vy_mps=0., speed_mps=0.)
                error = record['relative_direction_rad']
                turn['wz_rps'] = math.copysign(min(self.config.max_yaw_rate_rps,
                    self.config.heading_gain*abs(error)), error)
                if self.guard.check(turn, pose, now, extra_allowed=allowed) is None:
                    turn['reason'] = 'aligning_for_clearance'
                    return turn
        if reason is not None:
            record.update(valid=False, reason=reason, speed_mps=0., vx_mps=0., vy_mps=0., wz_rps=0.)
        return record
