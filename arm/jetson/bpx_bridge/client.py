"""Single-owner serial connection with heartbeats and no motion retransmission."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading
import time
from typing import Callable

from .protocol import Frame, MAX_SEQUENCE, ProtocolError, StreamDecoder, encode

ARMED_STATES = frozenset({"ARMING", "READY", "MOVING", "AT_TARGET", "RETURNING", "SEQUENCE_DONE"})
STATES = ARMED_STATES | {"HOMING", "STANDBY", "DISARMED", "STOPPED", "FAULT"}


class RobotError(RuntimeError):
    pass


class OutcomeUnknown(RobotError):
    """Command may have executed. Do not retry it automatically."""


class Rejected(RobotError):
    def __init__(self, code: str, state: str):
        self.code, self.state = code, state
        super().__init__(f"STM32 rejected/failed command: {code} (state={state})")


@dataclass(frozen=True)
class Status:
    state: str
    active_seq: int
    fault: str
    protocol_ready: bool
    last_seq: int


class RobotClient:
    def __init__(self, port: str, baudrate: int = 115200, serial_factory: Callable | None = None):
        self.port, self.baudrate = port, baudrate
        self._factory = serial_factory
        self._serial = None
        self._condition = threading.Condition()
        self._send_lock = threading.Lock()
        self._operation_lock = threading.Lock()
        # Serialize session release/close with heartbeat failure handling, never
        # with an entire MOVE/RETURN (which still needs an independent watchdog).
        self._session_lock = threading.RLock()
        self._pending: dict[int, list[Frame]] = {}
        self._pending_kinds: dict[int, str] = {}
        self._waypoint_supported = False
        self._seq = 1
        self._state = "DISARMED"
        self._failure: str | None = None
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None
        self._heartbeat: threading.Thread | None = None
        self.rejected_frames = 0
        self._owns_reference = False
        self._reference_epoch = 0

    @property
    def state(self) -> str:
        with self._condition:
            return self._state

    def connect(self) -> Status:
        if self._serial is not None:
            raise RobotError("Client is already connected")
        if self._factory is None:
            import serial
            factory = serial.Serial
        else:
            factory = self._factory
        # Exclusive access matters: two host controllers can corrupt sequencing and heartbeats.
        self._serial = factory(self.port, self.baudrate, timeout=0.05, write_timeout=0.5, exclusive=True)
        self._reader = threading.Thread(target=self._read_loop, name="bpx-usb-reader", daemon=True)
        self._reader.start()
        try:
            response = self._exchange("HELLO", (), 3.0, {"STATUS"})
            status = self._parse_status(response)
            with self._send_lock:
                self._seq = max(self._seq, status.last_seq + 1)
            self._heartbeat = threading.Thread(target=self._heartbeat_loop, name="bpx-heartbeat", daemon=True)
            self._heartbeat.start()
            return status
        except BaseException:
            self.close()
            raise

    def _send(self, kind: str, fields: tuple[str, ...]) -> int:
        with self._send_lock:
            if self._serial is None or self._stop.is_set():
                raise RobotError("USB link is closed")
            with self._condition:
                if self._failure and kind != "STOP":
                    raise OutcomeUnknown(self._failure)
                seq = self._seq
                if seq > MAX_SEQUENCE:
                    raise RobotError("Sequence exhausted; disarm and restart the controller")
                self._seq += 1
                self._pending[seq] = []
                self._pending_kinds[seq] = kind
            wire = encode(Frame(seq, kind, fields))
            try:
                written = self._serial.write(wire)
                if written != len(wire):
                    raise OSError("Partial USB write")
            except Exception as exc:
                with self._condition:
                    self._pending.pop(seq, None)
                    self._pending_kinds.pop(seq, None)
                    self._failure = f"USB write failed; command outcome unknown: {exc}"
                    self._condition.notify_all()
                raise OutcomeUnknown(self._failure) from exc
            return seq

    def _exchange(self, kind: str, fields: tuple[str, ...], timeout: float, terminal: set[str],
                  on_frame=None, *, on_wait: Callable[[], None] | None = None) -> Frame:
        if on_wait is not None and not callable(on_wait):
            raise ValueError("on_wait must be callable")
        seq = self._send(kind, fields)
        deadline = time.monotonic() + timeout
        next_wait = time.monotonic()
        try:
            while True:
                with self._condition:
                    queue = self._pending[seq]
                    while queue:
                        frame = queue.pop(0)
                        if frame.kind == "ERR":
                            if len(frame.fields) != 2:
                                raise OutcomeUnknown("Malformed ERR response")
                            raise Rejected(frame.fields[0], frame.fields[1])
                        if on_frame is not None:
                            on_frame(frame)
                        if frame.kind in terminal:
                            return frame
                    if self._failure:
                        raise OutcomeUnknown(self._failure)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise OutcomeUnknown(f"{kind} seq={seq} timed out. It must not be retried automatically.")
                    if on_wait is None:
                        self._condition.wait(remaining)
                        continue
                    # A pending terminal response always wins over another
                    # host-side action. Health and deadline are checked before
                    # leaving the lock; callbacks must promptly return and own
                    # any separate UART they access.
                    self.check_health()
                    if self._stop.is_set():
                        raise RobotError("USB link closed while waiting for response")
                    until_callback = next_wait - time.monotonic()
                    if until_callback > 0:
                        self._condition.wait(min(remaining, until_callback))
                        continue
                    next_wait = time.monotonic() + 0.02
                # Never hold _condition here: UART work must not prevent the
                # reader from queuing DONE/ERR or the heartbeat from advancing.
                on_wait()
        finally:
            with self._condition:
                self._pending.pop(seq, None)
                self._pending_kinds.pop(seq, None)

    def _read_loop(self) -> None:
        decoder = StreamDecoder()
        try:
            while not self._stop.is_set():
                data = self._serial.read(256)
                if not data:
                    continue
                for frame in decoder.feed(data):
                    with self._condition:
                        # Delayed replies from completed requests cannot change
                        # state, including the non-state CAPS completion token.
                        request_kind = self._pending_kinds.get(frame.seq)
                        if request_kind is None:
                            continue
                    # Validate the whole response before allowing it to change controller state.
                    state = None
                    if frame.kind == "STATUS":
                        state = self._parse_status(frame).state
                    elif request_kind == "CAPS" and frame.kind == "DONE" and len(frame.fields) == 1:
                        # Capabilities are payload, never a controller state.
                        pass
                    elif frame.kind in {"ACK", "DONE"} and len(frame.fields) == 1:
                        state = frame.fields[0]
                    elif frame.kind == "ERR" and len(frame.fields) == 2:
                        state = frame.fields[1]
                    elif frame.kind == "ENCODER":
                        self._parse_encoder(frame)
                    else:
                        raise ProtocolError("Malformed controller response")
                    if state is not None and state not in STATES:
                        raise ProtocolError("Unknown controller state")
                    with self._condition:
                        # Ignore delayed responses belonging to completed/expired transactions.
                        if frame.seq in self._pending:
                            if state is not None:
                                self._state = state
                            self._pending[frame.seq].append(frame)
                            self._condition.notify_all()
                self.rejected_frames = decoder.rejected
        except Exception as exc:
            if not self._stop.is_set():
                with self._condition:
                    self._failure = f"USB receive failed: {exc}; controller status cannot be confirmed"
                    self._condition.notify_all()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(0.2):
            with self._session_lock:
                if not self._owns_reference or self.state not in ARMED_STATES:
                    continue
                epoch = self._reference_epoch
            try:
                self._exchange("PING", (), 0.6, {"ACK"})
            except RobotError as exc:
                with self._session_lock:
                    # A PING from the old session may time out after STANDBY.
                    # Hold this lock through STOP so release cannot race the check.
                    if (self._stop.is_set() or not self._owns_reference or
                            self.state not in ARMED_STATES or epoch != self._reference_epoch):
                        continue
                    self._best_effort_stop()
                    with self._condition:
                        self._failure = f"Heartbeat failed: {exc}"
                        self._condition.notify_all()
                    return

    @staticmethod
    def _parse_status(frame: Frame) -> Status:
        try:
            if frame.kind != "STATUS" or len(frame.fields) != 5:
                raise ValueError("field count")
            state, active, fault, ready, last = frame.fields
            if state not in STATES or ready not in {"0", "1"} or not active.isdecimal() or not last.isdecimal():
                raise ValueError("status fields")
            active_seq, last_seq = int(active), int(last)
            if not 0 <= active_seq <= MAX_SEQUENCE or not 0 <= last_seq <= MAX_SEQUENCE:
                raise ValueError("sequence range")
            return Status(state, active_seq, fault, ready == "1", last_seq)
        except ValueError as exc:
            raise ProtocolError("Malformed STATUS response") from exc

    def status(self, timeout: float = 1.0) -> Status:
        return self._parse_status(self._exchange("STATUS", (), timeout, {"STATUS"}))

    def require_waypoint_support(self, timeout: float = 2.0) -> None:
        """Read-only check before ARM/gripper actions; reject old firmware early."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Capability timeout must be positive and finite")
        self._waypoint_supported = False
        try:
            response = self._exchange("CAPS", (), timeout, {"DONE"})
        except Rejected as exc:
            raise RobotError("Basket mode requires firmware with WAYPOINT_V1; flash the matching v1.5.0 firmware before running --basket") from exc
        if response.fields != ("WAYPOINT_V1",):
            raise RobotError(f"Firmware does not advertise WAYPOINT_V1: {response.fields}")
        self._waypoint_supported = True

    @staticmethod
    def _parse_encoder(frame: Frame) -> dict:
        try:
            if len(frame.fields) != 6:
                raise ValueError("field count")
            axis, bus, can_id, raw, counts, format_name = frame.fields
            if not axis.isdecimal() or not bus.isdecimal() or not can_id.isdecimal():
                raise ValueError("numeric fields")
            if int(axis) not in range(4) or int(bus) not in (1, 2) or not 0 <= int(can_id) <= 0x7FF:
                raise ValueError("axis/bus/CAN ID")
            if not re.fullmatch(r"[0-9A-Fa-f]{16}", raw) or not re.fullmatch(r"-?[0-9]+", counts) or format_name not in {"SIGNED32", "SIGNED56"}:
                raise ValueError("encoder data")
            return {"axis": int(axis), "bus": int(bus), "can_id": int(can_id), "raw_hex": raw,
                    "position_counts": int(counts), "format": format_name}
        except ValueError as exc:
            raise ProtocolError("Malformed ENCODER response") from exc

    def read_encoders(self) -> list[dict]:
        if self.state not in {"DISARMED", "STANDBY"}:
            raise RobotError("Read-only encoder diagnostics require DISARMED or STANDBY")
        records = []
        def collect(frame):
            if frame.kind == "ENCODER":
                records.append(self._parse_encoder(frame))
        self._exchange("READ_ENCODERS", (), 5.0, {"DONE"}, collect)
        if len(records) != 4 or {r["axis"] for r in records} != set(range(4)):
            raise RobotError("Encoder read did not return four distinct axes")
        return sorted(records, key=lambda r: r["axis"])

    def _motion(self, kind: str, fields: tuple[str, ...] = (), timeout: float = 130.0,
                *, on_wait: Callable[[], None] | None = None) -> Frame:
        if not self._operation_lock.acquire(blocking=False):
            raise RobotError("Another motion/reference command is already in progress")
        try:
            return self._exchange(kind, fields, timeout, {"DONE"}, on_wait=on_wait)
        except OutcomeUnknown:
            self._best_effort_stop()
            raise
        finally:
            self._operation_lock.release()

    def arm_reference(self, *, confirmed: bool, timeout: float = 6.0,
                      homing_timeout: float = 20.0) -> Frame:
        if not confirmed:
            raise RobotError("Confirm the observation pose established by the startup reset before ARM")
        if not all(math.isfinite(value) and value > 0 for value in (timeout, homing_timeout)):
            raise ValueError("ARM and startup homing timeouts must be positive and finite")
        if not self._operation_lock.acquire(blocking=False):
            raise RobotError("Another motion/reference command is already in progress")
        try:
            # Refresh even when connect() reported HOMING: model loading or a
            # delayed caller may have allowed autonomous startup to finish.
            # Waiting is read-only and does not establish heartbeat ownership.
            deadline = time.monotonic() + homing_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RobotError("Startup HOMING did not finish in time; ARM was not sent")
                current = self.status(timeout=min(1.0, remaining))
                if time.monotonic() >= deadline:
                    raise RobotError("Startup HOMING did not finish in time; ARM was not sent")
                if current.state == "STANDBY":
                    break
                if current.state != "HOMING":
                    raise RobotError(f"Cannot ARM from {current.state}; startup must complete in STANDBY")
                if self._stop.wait(min(0.1, max(0.0, deadline-time.monotonic()))):
                    raise RobotError("USB link closed while waiting for startup HOMING; ARM was not sent")

            with self._session_lock:
                self._owns_reference = True
                self._reference_epoch += 1
            try:
                # Send exactly once, after STANDBY. Only an uncertain ARM (not
                # a failed read-only startup wait) gets a best-effort STOP.
                return self._exchange("ARM", (), timeout, {"DONE"})
            except OutcomeUnknown:
                self._best_effort_stop()
                self._owns_reference = False
                raise
            except RobotError:
                self._owns_reference = False
                raise
        finally:
            self._operation_lock.release()

    def move_camera_mm(self, xyz: tuple[float, float, float], age_ms: int, timeout: float = 130.0) -> Frame:
        if not self._owns_reference:
            raise RobotError("This connection has not established its own reference; refusing motion")
        if self.state != "READY":
            raise RobotError("MOVE is allowed only at the observation pose (READY)")
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError("Target must contain three finite coordinates")
        if not isinstance(age_ms, int) or not 0 <= age_ms <= 2000:
            raise ValueError("Observation is stale or has invalid age")
        return self._motion("MOVE", tuple(f"{v:.3f}" for v in xyz) + (str(age_ms),), timeout)

    def return_to_reference(self, timeout: float = 130.0,
                            *, on_wait: Callable[[], None] | None = None) -> Frame:
        """Return once, optionally servicing other hardware while awaiting DONE.

        on_wait runs on the calling thread outside the USB response lock. It
        must return promptly; exceptions cancel the wait without retrying RETURN.
        """
        if not self._owns_reference:
            raise RobotError("This connection does not own the observation reference")
        if self.state not in {"AT_TARGET", "SEQUENCE_DONE"}:
            raise RobotError("RETURN requires AT_TARGET or SEQUENCE_DONE")
        return self._motion("RETURN", timeout=timeout, on_wait=on_wait)

    def move_joint_waypoint(self, joints, *, reference: bool = False, timeout: float = 130.0,
                            on_wait: Callable[[], None] | None = None) -> Frame:
        """Send one absolute joint target relative to the original observation pose.

        These angles are not incremental CAN commands or camera coordinates.
        reference=True is reserved for the all-zero final observation target.
        """
        if not self._waypoint_supported:
            raise RobotError("WAYPOINT_V1 capability must be checked before waypoint motion")
        if not self._owns_reference or self.state not in {"READY", "AT_TARGET", "SEQUENCE_DONE"}:
            raise RobotError("WAYPOINT requires an owned completed reference/target state")
        if len(joints) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in joints):
            raise ValueError("Waypoint must contain four finite joint angles")
        if type(reference) is not bool or (reference and any(v != 0 for v in joints)):
            raise ValueError("A reference waypoint requires four exactly zero angles")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Waypoint timeout must be positive and finite")
        fields = tuple(f"{v:.6f}" for v in joints) + ("1" if reference else "0",)
        result = self._motion("WAYPOINT", fields, timeout, on_wait=on_wait)
        expected = {("READY",)} if reference else {("AT_TARGET",), ("SEQUENCE_DONE",)}
        if result.fields not in expected:
            self._best_effort_stop()
            raise OutcomeUnknown(f"Unexpected WAYPOINT completion: {result}")
        return result

    def stop_motion(self) -> Frame:
        return self._exchange("STOP", (), 1.0, {"DONE"})

    def disarm(self) -> Frame:
        with self._session_lock:
            result = self._exchange("DISARM", (), 1.0, {"DONE"})
            self._owns_reference = False
            return result

    def standby(self) -> Frame:
        """Release the reference session while retaining the reference pose."""
        with self._session_lock:
            if self.state not in {"READY", "STANDBY"}:
                raise RobotError("STANDBY requires the observation reference (READY or STANDBY)")
            if self.state == "READY" and not self._owns_reference:
                raise RobotError("This connection does not own the observation reference")
            result = self._exchange("STANDBY", (), 1.0, {"DONE"})
            if result.fields != ("STANDBY",):
                raise OutcomeUnknown("Unexpected STANDBY completion")
            self._owns_reference = False
            return result

    def _best_effort_stop(self) -> None:
        try:
            self.stop_motion()
        except Exception:
            pass

    def check_health(self) -> None:
        with self._condition:
            if self._failure:
                raise OutcomeUnknown(self._failure)
            if self._state == "FAULT":
                raise RobotError("Controller entered FAULT")
            if self._owns_reference and self._state not in ARMED_STATES:
                raise RobotError(f"Observation reference session lost ({self._state})")

    def close(self) -> None:
        with self._session_lock:
            if self._serial is None:
                return
            if self._owns_reference and self.state in ARMED_STATES and not self._stop.is_set():
                self._best_effort_stop()
            self._stop.set()
            self._owns_reference = False
        if self._heartbeat is not None and threading.current_thread() is not self._heartbeat:
            self._heartbeat.join(timeout=1.5)
        if self._reader is not None and threading.current_thread() is not self._reader:
            self._reader.join(timeout=0.5)
        self._serial.close()
        self._serial = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()
