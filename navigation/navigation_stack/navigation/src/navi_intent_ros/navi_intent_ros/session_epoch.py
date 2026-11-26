"""Explicit localization and navigation session binding, independent of clocks.

An acknowledgement asserts that the planner discarded its old map/mission. It
cannot turn a new estimator process into a continuation of an old mission.
"""
import math


def valid_session_id(value):
    return (isinstance(value, str) and 0 < len(value) <= 128 and value.isascii()
            and all(c.isalnum() or c in '-_.' for c in value))


class LocalizationSessionTracker:
    def __init__(self):
        self.current_session = None
        self.pending_session = None
        self.navigation_session_id = None
        self.retired_sessions = set()
        self.reason = None
        self.retired_packet_count = 0
        self.retired_navigation_sessions = set()

    def observe(self, session_id, started_s):
        if (not valid_session_id(session_id) or type(started_s) not in (int, float)
                or not math.isfinite(started_s) or started_s < 0):
            raise ValueError('invalid localization session')
        session = (session_id, started_s)
        if self.current_session is None:
            self.current_session = session
        elif session != self.current_session:
            if session_id == self.current_session[0]:
                self.reason = 'localization_session_metadata_changed'
            elif session_id in self.retired_sessions:
                self.retired_packet_count += 1
                return 'retired_session_ignored'
            else:
                self.pending_session = session
                self.reason = 'localization_session_changed_new_mission_required'
        return self.reason

    def acknowledge(self, session_id, started_s, navigation_id):
        if not valid_session_id(navigation_id) or navigation_id in self.retired_navigation_sessions:
            return False
        target = (session_id, started_s)
        if self.reason is not None:
            if (self.pending_session != target or navigation_id == self.navigation_session_id
                    or session_id in self.retired_sessions):
                return False
            if target != self.current_session:
                self.retired_sessions.add(self.current_session[0])
            self.current_session = target
            self.pending_session = None
            self.reason = None
        elif target != self.current_session:
            return False
        if self.navigation_session_id is not None and self.navigation_session_id != navigation_id:
            self.retired_navigation_sessions.add(self.navigation_session_id)
        self.navigation_session_id = navigation_id
        return True
