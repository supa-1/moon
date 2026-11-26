"""Bounded single-owner scheduling, independent of ROS and planner algorithms.

Only pending scans are replaced. A running scan is allowed to finish, so a fast
producer cannot repeatedly cancel useful work. Epoch invalidation prevents its
result from committing and drops the pending old epoch. Controls are keyed,
bounded state changes and run before the next scan on the same owner thread.
"""
from dataclasses import dataclass
import threading
import time


@dataclass(frozen=True)
class WorkItem:
    kind: str
    payload: object
    generation: int
    submitted_monotonic: float


class LatestPlannerWorker:
    CONTROL_KEYS = frozenset(('control_active', 'return_home', 'external_stop', 'reset_session'))

    def __init__(self, process, *, on_error=None, clock=time.perf_counter, start=True,
                 name='navi-planner-owner', merge_pending=None):
        self._process, self._on_error, self._clock = process, on_error, clock
        self._merge_pending = merge_pending
        self._condition = threading.Condition()
        self._pending = None
        self._controls = {}
        self._generation = 0
        self._closed = False
        self._running = False
        self._stats = dict(submitted_scans=0, replaced_scans=0, completed_scans=0,
                           discarded_pending=0, failures=0, last_queue_wait_s=0.,
                           last_worker_total_s=0., max_worker_total_s=0.,
                           last_work_kind=None, completed_controls=0,
                           last_scan_queue_wait_s=0., last_scan_total_s=0.,
                           max_scan_total_s=0.)
        self._thread = None
        if start:
            self._thread = threading.Thread(target=self._run, name=name, daemon=True)
            self._thread.start()

    @property
    def generation(self):
        with self._condition:
            return self._generation

    def current(self, generation):
        with self._condition:
            return not self._closed and generation == self._generation

    def invalidate(self):
        with self._condition:
            self._generation += 1
            if self._pending is not None:
                self._stats['discarded_pending'] += 1
            self._pending = None
            self._condition.notify_all()
            return self._generation

    def submit_scan(self, payload):
        with self._condition:
            if self._closed:
                return False
            self._stats['submitted_scans'] += 1
            if self._pending is not None:
                self._stats['replaced_scans'] += 1
                if self._merge_pending is not None:
                    payload = self._merge_pending(self._pending.payload, payload)
            self._pending = WorkItem('scan', payload, self._generation, self._clock())
            self._condition.notify()
            return True

    def submit_control(self, key, payload):
        if key not in self.CONTROL_KEYS:
            raise ValueError('unsupported planner control: ' + key)
        with self._condition:
            if self._closed or key == 'reset_session' and key in self._controls:
                return False
            self._controls[key] = WorkItem(key, payload, self._generation, self._clock())
            self._condition.notify()
            return True

    def _take(self):
        if self._closed:
            return None
        if self._controls:
            # Disarm/stop changes precede reset, even if received later.
            key = next((key for key in ('control_active', 'external_stop', 'reset_session', 'return_home')
                        if key in self._controls))
            return self._controls.pop(key)
        result, self._pending = self._pending, None
        return result

    def run_one(self):
        """Deterministic scheduler hook; production invokes it on one thread."""
        with self._condition:
            if self._running:
                raise RuntimeError('planner worker already has an owner')
            item = self._take()
            if item is None:
                return False
            self._running = True
        began = self._clock()
        try:
            self._process(item)
        except Exception as exc:
            with self._condition:
                self._stats['failures'] += 1
            if self._on_error is not None:
                self._on_error(exc)
        finally:
            duration = self._clock() - began
            with self._condition:
                self._running = False
                if item.kind == 'scan':
                    self._stats['completed_scans'] += 1
                    self._stats['last_scan_queue_wait_s'] = began-item.submitted_monotonic
                    self._stats['last_scan_total_s'] = duration
                    self._stats['max_scan_total_s'] = max(self._stats['max_scan_total_s'], duration)
                else:
                    self._stats['completed_controls'] += 1
                self._stats['last_work_kind'] = item.kind
                self._stats['last_queue_wait_s'] = began - item.submitted_monotonic
                self._stats['last_worker_total_s'] = duration
                self._stats['max_worker_total_s'] = max(self._stats['max_worker_total_s'], duration)
                self._condition.notify_all()
        return True

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None or self._controls)
                if self._closed:
                    return
            self.run_one()

    def status(self):
        with self._condition:
            return dict(self._stats, generation=self._generation, busy=self._running,
                        pending_scans=int(self._pending is not None), pending_controls=len(self._controls),
                        closed=self._closed)

    def close(self, timeout=None):
        """Stop accepting work, discard pending work, and join the current owner.

        The caller must not access or destroy mutable planner state before True.
        No Python thread cancellation can interrupt a map update safely.
        """
        with self._condition:
            self._closed = True
            self._generation += 1
            self._pending = None
            self._controls.clear()
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
            return not self._thread.is_alive()
        with self._condition:
            return not self._running
