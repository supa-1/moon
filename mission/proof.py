"""Require fresh zero commands AND measured pose stability before arm motion."""
from __future__ import annotations

import math


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


class StationaryProof:
    def __init__(self, duration=1.0, max_speed=.02, max_yaw_rate=.04,
                 max_displacement=.01, max_rotation_deg=1., timeout=.35):
        self.duration, self.max_speed, self.max_yaw_rate = duration, max_speed, max_yaw_rate
        self.max_displacement,self.max_rotation_deg,self.timeout = max_displacement,max_rotation_deg,timeout
        self.reset()

    def reset(self):
        self.session = None
        self.previous = None
        self.anchor = None
        self.since = None
        self.last_progress = None

    def update(self, status, now):
        try:
            feedback = status['feedback']
            pose = feedback['sdk_odometry']
            position, yaw = pose['position'], pose['yaw_rad']
            stamp = feedback['odometry_timestamp_ms']
            age = status['sdk_send_completed_age_s']
            if (status.get('schema') != 'motion-status-v1' or status.get('execute') is not True or
                    not isinstance(status.get('session'), str) or not status['session'] or
                    status.get('task_interlock', {}).get('allowed') is not False or
                    feedback.get('ready') is not True or feedback.get('fault_latched') is not False or
                    feedback.get('sdk_odom_fresh') is not True or feedback.get('motion_state') != 6 or
                    status.get('sent_sdk_forward') != 0. or status.get('sent_sdk_yaw') != 0. or
                    not number(age) or not 0 <= age <= .25 or
                    not number(stamp) or len(position) != 3 or
                    not all(number(v) for v in (*position, yaw))):
                raise ValueError('No fresh measured stop')
            session = status['session']
            if session != self.session:
                self.reset()
                self.session = session
            current = (stamp, tuple(position), yaw, now)
            if self.previous is not None:
                old_stamp, old_position, old_yaw, old_received = self.previous
                if stamp == old_stamp:
                    return self.fresh(now)
                if stamp < old_stamp or now-old_received > self.timeout:
                    raise ValueError('Odometry progress interrupted')
                dt = (stamp-old_stamp)*.001
                distance = math.dist(position, old_position)
                turn = abs(math.atan2(math.sin(yaw-old_yaw), math.cos(yaw-old_yaw)))
                anchor_distance = math.dist(position, self.anchor[0]) if self.anchor else 0.
                anchor_turn = abs(math.atan2(math.sin(yaw-self.anchor[1]), math.cos(yaw-self.anchor[1]))) if self.anchor else 0.
                if (dt <= 0 or distance/dt > self.max_speed or turn/dt > self.max_yaw_rate or
                        anchor_distance > self.max_displacement or anchor_turn > math.radians(self.max_rotation_deg)):
                    self.since = None
                    self.anchor = None
            if self.since is None:
                self.since, self.anchor = now, (tuple(position), yaw)
            self.previous, self.last_progress = current, now
            return self.fresh(now)
        except (KeyError, TypeError, ValueError, OverflowError):
            self.reset()
            return False

    def fresh(self, now):
        return (self.since is not None and self.last_progress is not None and
                now-self.since >= self.duration and 0 <= now-self.last_progress <= self.timeout)
