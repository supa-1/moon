"""Pair corrected FAST-LIO quality with an exact-time base_link transform.

This bounded cache has no ROS or SDK dependencies. It never substitutes latest
TF, cached receipt time, or publication time for the original source timestamp.
"""
from __future__ import annotations

import json
import math


POSE_SCHEMA = "fastlio-motion-pose-v1"
QUALITY_SCHEMA = "fastlio-quality-v1"
QUALITY_TOPIC = "/fast_lio/localization_status"
GLOBAL_FRAME = "camera_init"
BODY_FRAME = "base_link"
MAX_AGE_S = 0.4
FUTURE_TOLERANCE_S = 0.05
MAX_QUALITY_BYTES = 65507
MAX_PENDING_REPORTS = 4


def _finite(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _vector(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    if not all(_finite(v) for v in value):
        return None
    return [float(v) for v in value]


def _reject_constant(value):
    raise ValueError("nonfinite_json_constant")


class FastLioPoseSampler:
    """Keep up to four quality reports; look up TF only when an intent is sent.

    ``lookup(global_frame, body_frame, source_stamp_s)`` must return a mapping
    with those frames, ``stamp_s``, ``position`` and xyzw ``orientation``.
    Receipt freshness uses monotonic time; source/publication freshness uses
    the ROS clock shared by the quality producer and transform listener.
    """

    def __init__(self):
        self._quality = None
        self._receipt = None
        self._receipt_ros = None
        self._progress = None
        self._session = None
        self._session_changed = False
        self._reason = "waiting_for_localization_quality"
        self._publisher_count = 0
        self._reports = []

    def _block(self, reason):
        self._quality = None
        self._reports.clear()
        self._reason = reason
        return False

    @staticmethod
    def _age_reason(quality, now_ros, *, include_stale=True):
        if not _finite(now_ros):
            return "invalid_ros_clock"
        # A stale field must not hide invalid or future evidence in another
        # field: only an otherwise valid timing gap may enter a zero-only hold.
        for key in ("source_stamp_s", "stamp_s"):
            stamp = quality.get(key)
            if not _finite(stamp) or stamp <= 0.0:
                return "invalid_quality_" + key
        for key in ("source_stamp_s", "stamp_s"):
            if now_ros - quality[key] < -FUTURE_TOLERANCE_S:
                return "future_quality_" + key
        if include_stale:
            for key in ("source_stamp_s", "stamp_s"):
                if now_ros - quality[key] > MAX_AGE_S:
                    return "stale_quality_" + key
        return None

    def receive_quality(self, payload, publisher_count, now_ros, now_monotonic):
        self._publisher_count = (publisher_count if type(publisher_count) is int
                                 and publisher_count >= 0 else 0)
        if self._publisher_count != 1:
            return self._block("quality_publisher_count_not_one")
        if self._session_changed:
            return self._block("localization_session_changed")
        if not _finite(now_monotonic):
            return self._block("invalid_monotonic_clock")
        try:
            if not isinstance(payload, (str, bytes)) or len(payload) > MAX_QUALITY_BYTES:
                return self._block("invalid_quality_json")
            quality = json.loads(payload, parse_constant=_reject_constant)
        except (ValueError, TypeError, UnicodeError, RecursionError):
            return self._block("invalid_quality_json")
        if not isinstance(quality, dict) or quality.get("schema") != QUALITY_SCHEMA:
            return self._block("invalid_quality_schema")
        if quality.get("valid") is not True or quality.get("corrected") is not True:
            return self._block("quality_not_corrected")
        if quality.get("restart_required", False) is not False:
            return self._block("quality_restart_required")
        if quality.get("global_frame") != GLOBAL_FRAME:
            return self._block("quality_global_frame_mismatch")
        session = quality.get("localization_session_id")
        if not isinstance(session, str) or not session.strip() or len(session) > 256:
            return self._block("invalid_localization_session")
        sequence = quality.get("sequence")
        if type(sequence) is not int or sequence < 0:
            return self._block("invalid_quality_sequence")
        reason = self._age_reason(quality, now_ros, include_stale=False)
        if reason:
            return self._block(reason)
        if self._session is not None and session != self._session:
            self._session_changed = True
            return self._block("localization_session_changed")
        progress = (sequence, quality["source_stamp_s"], quality["stamp_s"])
        if (self._progress is not None and progress != self._progress and any(
                new <= old for new, old in zip(progress, self._progress))):
            return self._block("quality_did_not_progress")
        reason = self._age_reason(quality, now_ros)
        if reason:
            return self._block(reason)
        if progress == self._progress:
            # A retransmission may retain its original lease, never renew it.
            return False
        # Retain only bounded scalar evidence; never the potentially large report.
        self._quality = {key: quality[key] for key in (
            "stamp_s", "source_stamp_s", "localization_session_id", "sequence")}
        self._session, self._progress = session, progress
        self._receipt, self._receipt_ros = float(now_monotonic), float(now_ros)
        self._reports.append((self._quality, self._receipt, self._receipt_ros))
        del self._reports[:-MAX_PENDING_REPORTS]
        self._reason = "quality_ready"
        return True

    def invalid_sample(self, reason, publisher_count=None):
        count = self._publisher_count if publisher_count is None else publisher_count
        count = count if type(count) is int and count >= 0 else 0
        packet = dict(schema=POSE_SCHEMA, valid=False, reason=reason,
                      publisher_count=count, source_count=count,
                      global_frame=GLOBAL_FRAME, body_frame=BODY_FRAME)
        if self._quality is not None:
            packet.update(self._quality)
            packet["received_stamp_s"] = self._receipt_ros
        return packet

    def sample(self, lookup, publisher_count, now_ros, now_monotonic):
        """Return explicit evidence or invalidity without waiting for any TF."""
        packet = self.invalid_sample(self._reason, publisher_count)
        if type(publisher_count) is not int or publisher_count != 1:
            # Losing uniqueness revokes the cache until a new report is received.
            self._block("quality_publisher_count_not_one")
            packet["reason"] = "quality_publisher_count_not_one"
            return packet
        if self._quality is None:
            return packet
        # Quality is published before TF by FAST-LIO. Retain an earlier exact
        # pair while the new report's TF is pending, without renewing any clock.
        latest_failure = None
        for report in reversed(self._reports):
            sampled = self._sample_report(lookup, publisher_count, now_ros,
                                          now_monotonic, report)
            if sampled["valid"]:
                return sampled
            if latest_failure is None:
                latest_failure = sampled
            if sampled["reason"] != "exact_source_transform_unavailable":
                # Malformed TF or expired evidence is not a cross-topic race.
                # Retain the newest pending-TF explanation only for expiry.
                # A malformed older fallback is a hard fault in its own right.
                if sampled["reason"] in ("stale_quality_source_stamp_s",
                                         "stale_quality_stamp_s",
                                         "stale_quality_reception"):
                    return latest_failure
                return sampled
        return latest_failure or packet

    def _sample_report(self, lookup, publisher_count, now_ros, now_monotonic, report):
        quality, receipt, receipt_ros = report
        packet = self.invalid_sample("quality_ready", publisher_count)
        packet.update(quality, received_stamp_s=receipt_ros)
        if not _finite(now_monotonic):
            packet["reason"] = "invalid_monotonic_clock"
            return packet
        if now_monotonic < receipt:
            packet["reason"] = "quality_reception_clock_regressed"
            return packet
        reason = self._age_reason(quality, now_ros)
        if reason:
            packet["reason"] = reason
            return packet
        if now_monotonic - receipt > MAX_AGE_S:
            packet["reason"] = "stale_quality_reception"
            return packet
        source = quality["source_stamp_s"]
        try:
            transform = lookup(GLOBAL_FRAME, BODY_FRAME, source)
        except Exception:
            packet["reason"] = "exact_source_transform_unavailable"
            return packet
        if not isinstance(transform, dict):
            packet["reason"] = "invalid_source_transform"
            return packet
        if (transform.get("global_frame") != GLOBAL_FRAME or
                transform.get("body_frame") != BODY_FRAME):
            packet["reason"] = "source_transform_frame_mismatch"
            return packet
        stamp = transform.get("stamp_s")
        if not _finite(stamp) or abs(stamp - source) > 1e-6:
            packet["reason"] = "source_transform_stamp_mismatch"
            return packet
        position = _vector(transform.get("position"), 3)
        orientation = _vector(transform.get("orientation"), 4)
        if position is None or orientation is None:
            packet["reason"] = "invalid_source_transform_pose"
            return packet
        norm = math.hypot(*orientation)
        if not math.isfinite(norm) or norm < 1e-9:
            packet["reason"] = "invalid_source_transform_quaternion"
            return packet
        packet.update(valid=True, reason="corrected_source_transform",
                      pose=dict(position=position,
                                orientation=[v/norm for v in orientation]))
        return packet
