"""Non-blocking progress journal and atomic map snapshots, without actuation.

Snapshots are evidence/checkpoints in a localization session, NOT permission to
resume an old world frame after FAST-LIO restarts. No implicit restore is offered.
"""
from __future__ import annotations

from datetime import datetime, timezone
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid

import numpy as np


FORMAT = 'navi-progress-v1'


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError('unsupported checkpoint value: ' + type(value).__name__)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=_json_default)


def capture_checkpoint(grid, mission, stamp_s, *, defer_serialization=False, raw_arrays=None):
    """Copy state on the planner thread; background writes never touch live state."""
    if not math.isfinite(float(stamp_s)):
        raise ValueError('checkpoint time must be finite')
    if raw_arrays is not None:
        raw = raw_arrays
        if (raw['log_odds'].flags.writeable or raw['observed'].flags.writeable
                or raw['scan_count'] != grid.scan_count):
            raise ValueError('shared checkpoint arrays must be immutable and from current scan')
    elif hasattr(grid, 'checkpoint_arrays'):
        raw = grid.checkpoint_arrays()
    else:
        snapshot = grid.snapshot()
        raw = dict(log_odds=np.array(grid.log_odds, dtype=np.float32, copy=True),
                   observed=snapshot.observed.copy(), origin_xy=snapshot.origin_xy,
                   resolution_m=snapshot.resolution_m, scan_count=grid.scan_count)
    log_odds, observed = raw['log_odds'], raw['observed']
    if log_odds.shape != observed.shape or log_odds.ndim != 2:
        raise ValueError('inconsistent checkpoint map')
    metadata = dict(format=FORMAT, scan_stamp_s=float(stamp_s),
                    mission=deepcopy(mission),
                    localization_restore='requires_relocalization_in_same_world_frame')
    data = dict(log_odds=log_odds, observed=observed,
                origin_xy=np.asarray(raw['origin_xy'], dtype=float),
                resolution_m=np.asarray(raw['resolution_m'], dtype=float),
                scan_count=np.asarray(raw['scan_count'], dtype=np.int64),
                _metadata=metadata)
    return data if defer_serialization else _serialize_checkpoint(data)


def _serialize_checkpoint(data):
    """Validate/serialize detached state; production calls this on the writer."""
    result = dict(data)
    if not np.isfinite(result['log_odds']).all():
        raise ValueError('nonfinite checkpoint map')
    if '_metadata' in result:
        result['metadata_json'] = np.asarray(_json(result.pop('_metadata')))
    return result


def write_checkpoint(path, data):
    """One-file transaction: readers see the previous or next complete snapshot."""
    path = Path(path)
    temporary = path.with_name(path.name + '.writing')
    try:
        data = _serialize_checkpoint(data)
        with temporary.open('wb') as handle:
            np.savez(handle, **data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        # Linux: also persist the rename, where the filesystem supports it.
        if os.name == 'posix':
            try:
                fd = os.open(str(path.parent), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_checkpoint(path):
    """Offline inspection only. Does not replace any running mapper/mission."""
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in
                ('log_odds', 'observed', 'origin_xy', 'resolution_m',
                 'scan_count', 'metadata_json')}
    metadata = json.loads(str(data.pop('metadata_json').item()))
    if metadata.get('format') != FORMAT:
        raise ValueError('unsupported checkpoint format')
    if (data['log_odds'].ndim != 2
            or data['observed'].shape != data['log_odds'].shape
            or not np.isfinite(data['log_odds']).all()
            or data['origin_xy'].shape != (2,)
            or not np.isfinite(data['origin_xy']).all()
            or not math.isfinite(float(data['resolution_m']))
            or float(data['resolution_m']) <= 0):
        raise ValueError('invalid checkpoint geometry')
    data['metadata'] = metadata
    return data


class ProgressArchive:
    """Bounded pose queue + latest-only checkpoint slot and a single IO worker."""
    def __init__(self, directory, *, queue_size=2048, flush_period_s=.5,
                 fsync_period_s=2.0):
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._queue = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._pending_checkpoint = None
        self._closed = threading.Event()
        self._last_error = None
        self._dropped_poses = 0
        self._poses_written = 0
        self._checkpoints_written = 0
        self._checkpoints_replaced = 0
        self._checkpoint_capture_s = 0.
        self._checkpoint_capture_max_s = 0.
        self._checkpoint_write_s = 0.
        self._checkpoint_write_max_s = 0.
        self.flush_period_s = float(flush_period_s)
        self.fsync_period_s = float(fsync_period_s)
        self._thread = threading.Thread(target=self._run, name='navi-progress-writer',
                                        daemon=True)
        self._thread.start()

    @classmethod
    def new_session(cls, parent, **kwargs):
        session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        return cls(Path(parent).expanduser() / session, **kwargs)

    def submit_pose(self, record):
        if self._closed.is_set():
            return False
        if not self._thread.is_alive():
            with self._lock:
                self._dropped_poses += 1
                self._last_error = 'recording worker is not running'
            return False
        row = dict(record)
        for field in ('x', 'y', 'yaw', 'stamp_s'):
            if field not in row or not math.isfinite(float(row[field])):
                raise ValueError('pose needs finite ' + field)
        row['received_wall_s'] = time.time()
        try:
            self._queue.put_nowait(deepcopy(row))
            return True
        except queue.Full:
            with self._lock:
                self._dropped_poses += 1
            return False

    def submit_checkpoint(self, grid, mission, stamp_s, *, raw_arrays=None):
        if self._closed.is_set():
            return False
        started = time.perf_counter()
        data = capture_checkpoint(grid, mission, stamp_s, defer_serialization=True,
                                  raw_arrays=raw_arrays)
        duration = time.perf_counter()-started
        with self._lock:
            self._checkpoint_capture_s = duration
            self._checkpoint_capture_max_s = max(self._checkpoint_capture_max_s, duration)
            if self._pending_checkpoint is not None:
                self._checkpoints_replaced += 1
            self._pending_checkpoint = data
        return True

    def status(self):
        with self._lock:
            return dict(directory=str(self.directory), poses_written=self._poses_written,
                        checkpoints_written=self._checkpoints_written,
                        checkpoints_replaced=self._checkpoints_replaced,
                        checkpoint_capture_s=self._checkpoint_capture_s,
                        checkpoint_capture_max_s=self._checkpoint_capture_max_s,
                        checkpoint_write_s=self._checkpoint_write_s,
                        checkpoint_write_max_s=self._checkpoint_write_max_s,
                        dropped_poses=self._dropped_poses, error=self._last_error)

    def _error(self, exception):
        with self._lock:
            self._last_error = type(exception).__name__ + ': ' + str(exception)

    def _run(self):
        handle = None
        last_flush = last_sync = time.monotonic()
        try:
            # A temporary mount/open error must not silently kill recording.
            # Keep the bounded queue intact while retrying; close reports any
            # queue it could not drain instead of claiming a successful flush.
            while handle is None:
                try:
                    handle = (self.directory / 'poses.jsonl').open('a', encoding='utf-8')
                except OSError as exc:
                    self._error(exc)
                    if self._closed.wait(.2):
                        return
            while True:
                try:
                    row = self._queue.get(timeout=.05)
                except queue.Empty:
                    row = None
                if row is not None:
                    try:
                        handle.write(_json(row)+'\n')
                        with self._lock:
                            self._poses_written += 1
                    except (OSError, ValueError, TypeError) as exc:
                        self._error(exc)
                        with self._lock:
                            self._dropped_poses += 1
                with self._lock:
                    checkpoint = self._pending_checkpoint
                    self._pending_checkpoint = None
                if checkpoint is not None:
                    write_started = time.perf_counter()
                    try:
                        write_checkpoint(self.directory / 'latest.npz', checkpoint)
                        with self._lock:
                            self._checkpoints_written += 1
                    except (OSError, ValueError, TypeError) as exc:
                        self._error(exc)
                    finally:
                        duration = time.perf_counter()-write_started
                        with self._lock:
                            self._checkpoint_write_s = duration
                            self._checkpoint_write_max_s = max(self._checkpoint_write_max_s, duration)
                now = time.monotonic()
                if now-last_flush >= self.flush_period_s:
                    try:
                        handle.flush()
                        last_flush = now
                        if now-last_sync >= self.fsync_period_s:
                            os.fsync(handle.fileno())
                            last_sync = now
                    except OSError as exc:
                        self._error(exc)
                if self._closed.is_set() and self._queue.empty():
                    with self._lock:
                        if self._pending_checkpoint is None:
                            break
        except OSError as exc:
            self._error(exc)
        finally:
            if handle is not None:
                try:
                    handle.flush()
                    os.fsync(handle.fileno())
                    handle.close()
                except OSError as exc:
                    self._error(exc)

    def close(self, timeout_s=5.0):
        self._closed.set()
        self._thread.join(timeout_s)
        with self._lock:
            pending = self._pending_checkpoint is not None
        return not self._thread.is_alive() and self._queue.empty() and not pending


__all__ = ['ProgressArchive', 'capture_checkpoint', 'write_checkpoint', 'read_checkpoint']
