"""Read-only diagnostic collection, bounded asynchronous JSONL and rotation."""
from collections import Counter
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import uuid


class _Handler(RotatingFileHandler):
    def handleError(self, record):
        # Let the worker account for errors instead of silently swallowing them.
        raise sys.exc_info()[1]


class DebugWriter:
    """One private session; retention only rotates this session's debug files."""
    def __init__(self, directory, max_bytes=10*1024*1024, keep_files=10,
                 queue_size=1024, max_record_bytes=65536, handler_factory=_Handler):
        if max_bytes < 1024 or keep_files < 2 or queue_size < 1 or max_record_bytes < 512:
            raise ValueError('invalid debug log size, retention or queue limit')
        self.directory = Path(directory).expanduser()
        self.max_record_bytes = min(max_record_bytes, max_bytes-128)
        self._queue = queue.Queue(maxsize=queue_size)
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._written = self._dropped = self._errors = self._oversized = 0
        self._error = self._last_error = None
        self._handler_factory = handler_factory
        self._max_bytes, self._keep_files = max_bytes, keep_files
        self._thread = threading.Thread(target=self._run, name='navi-debug-writer', daemon=True)
        self._thread.start()

    @classmethod
    def new_session(cls, parent, **kwargs):
        name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        return cls(Path(parent).expanduser()/name, **kwargs)

    def submit(self, row):
        # Detach from mutable input before handing it to the disk thread.
        try:
            line = json.dumps(row, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
            if len(line.encode('utf-8'))+1 > self.max_record_bytes:
                reduced = {k: row[k] for k in ('schema', 'sequence', 'wall_s', 'elapsed_s', 'ros_s', 'kind') if k in row}
                reduced.update(truncated=True, original_bytes=len(line),
                               payload={'note': 'record exceeded debug_max_record_bytes'})
                line = json.dumps(reduced, ensure_ascii=True, allow_nan=False)
                with self._lock:
                    self._oversized += 1
            if self._closed.is_set() or not self._thread.is_alive():
                raise queue.Full
            self._queue.put_nowait(line)
            return True
        except (queue.Full, TypeError, ValueError):
            with self._lock:
                self._dropped += 1
            return False

    def status(self):
        with self._lock:
            return dict(directory=str(self.directory), written=self._written,
                        dropped=self._dropped, oversized=self._oversized,
                        write_errors=self._errors, error=self._error, last_error=self._last_error,
                        queued=self._queue.qsize(), worker_alive=self._thread.is_alive())

    def _failed(self, exc):
        with self._lock:
            self._error = self._last_error = type(exc).__name__+': '+str(exc)
            self._errors += 1

    def _run(self):
        handler = None
        metadata_saved = False
        last_sync = time.monotonic()
        try:
            while True:
                if self._closed.is_set() and self._queue.empty():
                    break
                if handler is None:
                    try:
                        self.directory.mkdir(parents=True, exist_ok=True)
                        handler = self._handler_factory(str(self.directory/'debug.jsonl'),
                            maxBytes=self._max_bytes, backupCount=self._keep_files-1,
                            encoding='utf-8', delay=False)
                        handler.setFormatter(logging.Formatter('%(message)s'))
                    except OSError as exc:
                        self._failed(exc)
                        if self._closed.wait(.2):
                            break
                        continue
                try:
                    line = self._queue.get(timeout=.1)
                except queue.Empty:
                    line = None
                if line is not None:
                    try:
                        if not metadata_saved:
                            record = json.loads(line)
                            if record.get('kind') == 'session_start':
                                with (self.directory/'session.json').open('w', encoding='utf-8') as metadata:
                                    metadata.write(line+'\n')
                                    metadata.flush()
                                    os.fsync(metadata.fileno())
                                metadata_saved = True
                        handler.emit(logging.LogRecord('navi_debug', logging.INFO, '', 0, line, (), None))
                        with self._lock:
                            self._written += 1
                            self._error = None
                    except (OSError, ValueError) as exc:
                        self._failed(exc)
                        with self._lock:
                            self._dropped += 1
                        # Reopen after a mount/disk failure; callbacks never wait.
                        try:
                            handler.close()
                        except OSError:
                            pass
                        handler = None
                        continue
                if handler is not None and time.monotonic()-last_sync >= 2.:
                    try:
                        handler.flush()
                        if handler.stream is not None:
                            os.fsync(handler.stream.fileno())
                    except OSError as exc:
                        self._failed(exc)
                    last_sync = time.monotonic()
        finally:
            if handler is not None:
                try:
                    handler.flush()
                    if handler.stream is not None:
                        os.fsync(handler.stream.fileno())
                    handler.close()
                except OSError as exc:
                    self._failed(exc)

    def close(self, timeout_s=5.):
        self._closed.set()
        self._thread.join(timeout_s)
        return not self._thread.is_alive() and self._queue.empty() and self._error is None


def motion_kind(data):
    """Classify advice, never infer actual hardware motion from it."""
    if data.get('valid') is not True:
        return 'invalid'
    try:
        vx, vy, wz = (float(data.get(k, 0.)) for k in ('vx_mps', 'vy_mps', 'wz_rps'))
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            return 'malformed'
    except (TypeError, ValueError):
        return 'malformed'
    if abs(vx) <= 1.e-6 and abs(vy) <= 1.e-6:
        return 'turning' if abs(wz) > 1.e-6 else 'zero'
    return 'reverse' if vx < -1.e-6 else 'translation'


class DebugCollector:
    """Full intents, sampled planner/estimator JSON and independent heartbeats."""
    def __init__(self, writer, clock=time.monotonic, wall_clock=time.time):
        self.writer, self.clock, self.wall_clock = writer, clock, wall_clock
        self.started = self.last_tick = clock()
        self.sequence = 0
        self.counts, self.last_counts = Counter(), Counter()
        self.last_received, self.last_keys, self.latest = {}, {}, {}
        self.last_json_received, self.malformed_counts = {}, Counter()
        self.last_status_sample = -math.inf
        self.last_diagnostic_sample = {}
        self.last_ros = None
        self.last_intent_sequence = None

    def emit(self, kind, payload, ros_s=None):
        self.sequence += 1
        return self.writer.submit(dict(schema='navi-debug-v1', sequence=self.sequence,
            wall_s=self.wall_clock(), elapsed_s=self.clock()-self.started,
            ros_s=ros_s, kind=kind, payload=payload))

    def received(self, channel):
        self.counts[channel] += 1
        self.last_received[channel] = self.clock()

    def ingest_json(self, channel, raw, ros_s=None):
        self.received(channel)
        try:
            data = json.loads(raw, parse_constant=lambda value: None)
            if not isinstance(data, dict):
                raise ValueError('expected JSON object')
        except (ValueError, TypeError, RecursionError) as exc:
            self.malformed_counts[channel] += 1
            self.emit('malformed_message', dict(channel=channel, error=str(exc), raw=str(raw)[:512]), ros_s)
            return
        self.latest[channel] = data
        self.last_json_received[channel] = self.clock()
        fields = ('state', 'reason', 'planner_reason', 'motion_mode', 'valid', 'paused',
                  'control_active', 'strategy', 'recovery_phase', 'selected_branch_id',
                  'pending_count', 'visited_count', 'deferred_count', 'mission_result')
        key = {name: data[name] for name in fields if name in data}
        if channel == 'localization_status':
            # Discrete estimator/session changes are useful immediately. Metric
            # values and counters stay OUT of this key to keep steady logging
            # at <=2 Hz, even if the source publishes at the LiDAR frame rate.
            fields = ('schema', 'valid', 'corrected', 'reason', 'frame_id',
                      'body_frame', 'localization_session_id', 'session_started_s',
                      'restart_required', 'recovery_active', 'recovery_state',
                      'recovery_phase', 'recovery_reason', 'recovery_pending')
            key = {name: data[name] for name in fields if name in data}
        if channel == 'motion_status':
            fields = ('schema', 'valid', 'reason', 'state', 'execute', 'enabled',
                      'armed', 'connected', 'sdk_connected', 'control_mode',
                      'motion_state', 'session_id', 'navigation_session_id',
                      'localization_session_id')
            key = {name: data[name] for name in fields if name in data}
        if channel == 'intent':
            key['advice_motion'] = motion_kind(data)
            number = data.get('sequence')
            if type(number) is int:
                previous = self.last_intent_sequence
                if previous is not None and number != previous+1:
                    self.emit('intent_sequence_gap', dict(previous=previous, current=number,
                        note='subscriber-observed gap or output-node restart'), ros_s)
                self.last_intent_sequence = number
            self.emit('intent', data, ros_s)
        changed = key != self.last_keys.get(channel)
        if changed:
            self.emit('state_change', dict(channel=channel, previous=self.last_keys.get(channel),
                                          current=key, snapshot=data), ros_s)
            self.last_keys[channel] = key
        if channel == 'status' and self.clock()-self.last_status_sample >= 1.:
            self.emit('status', data, ros_s)
            self.last_status_sample = self.clock()
        if channel in ('localization_status', 'motion_status') and (changed or
                self.clock()-self.last_diagnostic_sample.get(channel, -math.inf) >= .5):
            # Retain the ENTIRE source object, including future metric/recovery
            # fields, source stamps and session IDs. DebugWriter still provides
            # its normal bounded queue/record limits; callbacks never do IO.
            self.emit(channel, data, ros_s)
            self.last_diagnostic_sample[channel] = self.clock()

    def command(self, channel, data, ros_s=None):
        self.received(channel)
        self.emit('command_observed', dict(channel=channel, data=data,
                  note='receipt by logger does not prove planner receipt or hardware execution'), ros_s)

    def observation(self, channel, data, ros_s=None):
        self.received(channel)
        self.latest[channel] = data
        if channel == 'odometry':
            self.emit(channel, data, ros_s)

    def heartbeat(self, ros_s=None):
        now = self.clock()
        duration = max(now-self.last_tick, 1.e-9)
        channels = ('intent', 'status', 'scan', 'odometry', 'localization_status', 'motion_status')
        ages = {name: (None if name not in self.last_received else now-self.last_received[name])
                for name in channels}
        rates = {name: (self.counts[name]-self.last_counts[name])/duration for name in channels}
        missing = [name for name, age in ages.items() if age is None or age > 2.]
        if ros_s is not None and self.last_ros is not None and ros_s < self.last_ros:
            self.emit('ros_clock_backwards', dict(previous=self.last_ros, current=ros_s), ros_s)
        self.last_ros = ros_s
        payload = dict(received=dict(self.counts), receipt_age_s=ages, receipt_rate_hz=rates,
                       no_recent_messages=missing, scan=self.latest.get('scan'), writer=self.writer.status(),
                       json_receipt_age_s={name: (None if name not in self.last_json_received
                           else now-self.last_json_received[name])
                           for name in ('intent', 'status', 'localization_status', 'motion_status')},
                       malformed_messages=dict(self.malformed_counts))
        self.emit('heartbeat', payload, ros_s)
        self.last_tick, self.last_counts = now, self.counts.copy()
        return payload
