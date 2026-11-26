"""Bounded UART driver for the user's 9600-baud Hiwonder servo controller.

Packets have 55-55, length, command and parameters, with no checksum. This
is the controller interface, not the 115200-baud direct servo bus protocol.
Connection and port closure never move or unload a servo. Default movement
completion is timed; feedback must be explicitly enabled and is not a grasp
or force measurement.
Repeated grasp sessions send intentional periodic close commands when the
owner requests them. They never retry a failed or uncertain UART write.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable


class GripperError(RuntimeError):
    """Serial/protocol failure; a motion command may already have executed."""


@dataclass(frozen=True)
class GripperConfig:
    port: str = "/dev/ttyTHS1"
    servo_id: int = 1
    baudrate: int = 9600
    open_position: int = 350
    close_position: int = 700
    move_ms: int = 500
    settle_ms: int = 200
    timeout_s: float = 3.0
    tolerance: int = 15
    feedback: bool = False

    def __post_init__(self):
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError("Gripper port must be a nonempty serial device path")
        for name in ("servo_id", "baudrate", "open_position", "close_position",
                     "move_ms", "settle_ms", "tolerance"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 0 <= self.servo_id <= 253:
            raise ValueError("Gripper servo_id must be between 0 and 253")
        if self.baudrate != 9600:
            raise ValueError("This controller requires baudrate 9600")
        if not 350 <= self.open_position < self.close_position <= 700:
            raise ValueError("Gripper positions must satisfy 350 <= open < close <= 700")
        if type(self.feedback) is not bool:
            raise ValueError("Gripper feedback must be a boolean")
        if not 20 <= self.move_ms <= 30000:
            raise ValueError("Gripper move_ms must be between 20 and 30000")
        if self.settle_ms < 0:
            raise ValueError("Gripper settle_ms must be nonnegative")
        if not 0 <= self.tolerance < self.close_position - self.open_position:
            raise ValueError("Gripper tolerance must be nonnegative and less than the position span")
        if (isinstance(self.timeout_s, bool)
                or not isinstance(self.timeout_s, (int, float))
                or not math.isfinite(self.timeout_s) or self.timeout_s <= 0):
            raise ValueError("Gripper timeout_s must be finite and positive")


class HiwonderGripper:
    """Synchronous API with short, interruptible waits and no motion retries.

    Call methods from one owning thread. health_check is invoked throughout
    waits and its exceptions, including KeyboardInterrupt, propagate unchanged.
    On a failed motion, the owner can use motion_pending to decide to send STOP.
    Closing the serial port does not stop or release the servo.
    """

    _MOVE = 0x03
    _POSITION = 0x15
    _UNLOAD = 0x14
    _POLL_S = 0.02
    _WRITE_TIMEOUT_S = 0.02
    _MAX_READ_S = 3.0
    _CONNECT_SETTLE_S = 0.5
    _STOP_READ_S = 0.2
    _RAW_LIMIT = 96

    def __init__(self, config: GripperConfig = GripperConfig(), serial_factory=None,
                 clock=time.monotonic, sleep=time.sleep):
        if not isinstance(config, GripperConfig):
            raise TypeError("config must be a GripperConfig")
        self.config = config
        self._factory = serial_factory
        self._clock = clock
        self._sleep = sleep
        self._serial = None
        self._rx = bytearray()
        self._raw_rx = bytearray()
        self._raw_count = 0
        self._motion_pending = False
        self._repeat_state = "idle"
        self._repeat_last_started = None

    @property
    def motion_pending(self) -> bool:
        """True after MOVE until completion, explicit unload, or a sent hold."""
        return self._motion_pending

    def connect(self, *, probe: bool = False) -> int | None:
        """Open UART, allow 500 ms startup, and optionally read actual position."""
        if self._serial is not None:
            raise GripperError("Gripper is already connected")
        try:
            if self._factory is None:
                import serial
                factory = serial.Serial
            else:
                factory = self._factory
            self._serial = factory(
                self.config.port, self.config.baudrate, bytesize=8, parity="N",
                stopbits=1, timeout=self._POLL_S,
                write_timeout=self._WRITE_TIMEOUT_S, exclusive=True)
        except Exception as exc:
            raise GripperError(f"Cannot open gripper UART {self.config.port}: {exc}") from exc
        self._rx.clear()
        try:
            self._wait_until(self._clock() + self._CONNECT_SETTLE_S, None)
            return self.read_position() if probe else None
        except BaseException:
            # Preserve the probe's original exception, including Ctrl+C.
            try:
                self.close()
            except Exception:
                pass
            raise

    def _require_serial(self):
        if self._serial is None:
            raise GripperError("Gripper UART is not connected")
        return self._serial

    @staticmethod
    def _check_health(health_check):
        if health_check is not None:
            health_check()

    def _packet(self, command: int, parameters: bytes = b"") -> bytes:
        return b"\x55\x55" + bytes((len(parameters) + 2, command)) + parameters

    def _move_parameters(self, position: int, duration_ms: int) -> bytes:
        return (b"\x01" + duration_ms.to_bytes(2, "little")
                + bytes((self.config.servo_id,)) + position.to_bytes(2, "little"))

    def _move_wire_time(self) -> float:
        # Ten bytes, each carrying a start bit, eight data bits and one stop bit.
        return 10 * 10 / self.config.baudrate

    def _write(self, command: int, parameters: bytes = b"", *, deadline=None):
        serial_port = self._require_serial()
        packet = self._packet(command, parameters)
        remaining = self._WRITE_TIMEOUT_S
        if deadline is not None:
            remaining = min(remaining, deadline - self._clock())
            if remaining <= 0:
                raise GripperError("Timed out before gripper UART write")
        try:
            serial_port.write_timeout = remaining
            written = serial_port.write(packet)
        except Exception as exc:
            raise GripperError(f"Gripper UART write failed; command was not retried: {exc}") from exc
        if written != len(packet):
            raise GripperError(
                f"Partial gripper UART write ({written}/{len(packet)}); command was not retried")
        # Serial.flush() may wait indefinitely on a broken link. write_timeout
        # bounds submission; never flush or automatically retransmit a MOVE.

    def _extract_position(self) -> int | None:
        """Read one-servo replies; reject echoes, wrong ID/count and noise."""
        while True:
            start = self._rx.find(b"\x55\x55")
            if start < 0:
                self._rx[:] = b"\x55" if self._rx.endswith(b"\x55") else b""
                return None
            if start:
                del self._rx[:start]
            if len(self._rx) < 6:
                return None
            if (self._rx[2] != 6 or self._rx[3] != self._POSITION
                    or self._rx[4] != 1 or self._rx[5] != self.config.servo_id):
                del self._rx[0]
                continue
            if len(self._rx) < 8:
                return None
            packet = self._rx[:8]
            position = int.from_bytes(packet[6:8], "little")
            if position > 1000:
                del self._rx[0]
                continue
            del self._rx[:8]
            return position

    def _read_timeout(self) -> GripperError:
        raw = self._raw_rx.hex(" ").upper() if self._raw_rx else "<empty>"
        return GripperError(
            f"Timed out reading a valid controller position response; "
            f"RX bytes={self._raw_count}, first {self._RAW_LIMIT} bytes: {raw}")

    def read_position(self, health_check: Callable | None = None) -> int:
        """Read actual position with one request and a maximum 3-second wait."""
        return self._read_position_until(
            self._clock() + min(self.config.timeout_s, self._MAX_READ_S), health_check)

    def _read_position_until(self, deadline: float, health_check) -> int:
        serial_port = self._require_serial()
        self._check_health(health_check)
        if self._clock() >= deadline:
            raise GripperError("Timed out reading gripper position")
        self._rx.clear()
        self._raw_rx.clear()
        self._raw_count = 0
        try:
            # Discard already queued replies from an earlier request. This
            # protocol has no transaction IDs; permit only one request at a time.
            serial_port.reset_input_buffer()
        except Exception as exc:
            raise GripperError(f"Cannot clear gripper UART input: {exc}") from exc
        self._check_health(health_check)
        if self._clock() >= deadline:
            raise GripperError("Timed out reading gripper position")
        self._write(self._POSITION, bytes((1, self.config.servo_id)), deadline=deadline)
        while self._clock() < deadline:
            self._check_health(health_check)
            try:
                serial_port.timeout = min(self._POLL_S, max(0.0, deadline - self._clock()))
                chunk = serial_port.read(64)
            except Exception as exc:
                raise GripperError(f"Gripper UART read failed: {exc}") from exc
            self._check_health(health_check)
            if chunk:
                self._raw_count += len(chunk)
                self._raw_rx.extend(chunk[:max(0, self._RAW_LIMIT - len(self._raw_rx))])
            if self._clock() >= deadline:
                break
            if chunk:
                self._rx.extend(chunk)
                position = self._extract_position()
                if position is not None:
                    return position
            else:
                # Also yield for test adapters/nonblocking serial backends.
                self._pause_until(deadline, health_check)
        raise self._read_timeout()

    def _pause_until(self, deadline: float, health_check):
        self._check_health(health_check)
        remaining = deadline - self._clock()
        if remaining > 0:
            self._sleep(min(self._POLL_S, remaining))
        self._check_health(health_check)

    def _wait_until(self, deadline: float, health_check):
        while self._clock() < deadline:
            self._pause_until(deadline, health_check)
        self._check_health(health_check)

    def _begin_move(self, position: int, health_check) -> float:
        self._require_serial()
        self._check_health(health_check)
        if self._repeat_state != "idle":
            raise GripperError("Repeated grasp session must finish or stop before another move")
        if self._motion_pending:
            raise GripperError("Previous gripper motion is unresolved; send STOP before another move")
        parameters = self._move_parameters(position, self.config.move_ms)
        # Even a short write or interrupted write has an uncertain outcome.
        self._motion_pending = True
        self._write(self._MOVE, parameters)
        # A delayed UART write must not consume the servo's movement/settle
        # allowance. Count that interval after the entire command was submitted.
        started = self._clock()
        self._check_health(health_check)
        return started

    def _wait_motion(self, started: float, health_check):
        self._wait_until(started + self._move_wire_time()
                         + (self.config.move_ms + self.config.settle_ms) / 1000.0,
                         health_check)

    def open(self, health_check: Callable | None = None) -> int | None:
        """Open once; normally timed, or require position with feedback enabled."""
        started = self._begin_move(self.config.open_position, health_check)
        self._wait_motion(started, health_check)
        if not self.config.feedback:
            self._motion_pending = False
            return None
        deadline = self._clock() + self.config.timeout_s
        while self._clock() < deadline:
            position = self._read_position_until(
                min(deadline, self._clock() + min(self.config.timeout_s, self._MAX_READ_S)),
                health_check)
            if abs(position - self.config.open_position) <= self.config.tolerance:
                self._check_health(health_check)
                self._motion_pending = False
                return position
            self._pause_until(deadline, health_check)
        raise GripperError("Gripper did not reach the open position before timeout")

    def grasp(self, health_check: Callable | None = None) -> int | None:
        """Close once, wait, and report position; this does not verify a grasp.

        An object can prevent reaching close_position, so do not insist on that
        endpoint or automatically retry the close command.
        """
        started = self._begin_move(self.config.close_position, health_check)
        self._wait_motion(started, health_check)
        position = self.read_position(health_check=health_check) if self.config.feedback else None
        self._check_health(health_check)
        self._motion_pending = False
        return position

    def _clear_repeated_grasp(self):
        self._repeat_state = "idle"
        self._repeat_last_started = None

    def _send_repeated_grasp(self, health_check) -> float:
        try:
            self._require_serial()
            self._check_health(health_check)
            # A periodic command is intentional, but an uncertain write must
            # disable subsequent refreshes instead of becoming a UART retry.
            self._motion_pending = True
            self._write(self._MOVE,
                        self._move_parameters(self.config.close_position, self.config.move_ms))
            started = self._clock()
            self._repeat_last_started = started
            self._check_health(health_check)
            return started
        except BaseException:
            self._repeat_state = "failed"
            raise

    def start_repeated_grasp(self, health_check: Callable | None = None) -> float:
        """Send the first close without waiting; return its post-write time.

        The owner schedules refreshes explicitly from its single control loop.
        No background thread, automatic refresh, or failed-write retry exists.
        """
        self._require_serial()
        self._check_health(health_check)
        if self._repeat_state != "idle":
            raise GripperError("Repeated grasp session already exists; finish or stop it first")
        if self._motion_pending:
            raise GripperError("Previous gripper motion is unresolved; send STOP before another move")
        self._repeat_state = "active"
        return self._send_repeated_grasp(health_check)

    def refresh_grasp(self, health_check: Callable | None = None) -> float:
        """Send one periodic close for a healthy session, without waiting."""
        self._require_serial()
        if self._repeat_state != "active":
            raise GripperError("No healthy repeated grasp session; refresh was not sent")
        return self._send_repeated_grasp(health_check)

    def finish_repeated_grasp(self, health_check: Callable | None = None) -> int | None:
        """End refreshes, wait only the last move's remainder, then read if enabled.

        Sends no MOVE or unload. A blocked gripper may report a position short
        of close_position; a position reading does not prove object capture.
        """
        self._require_serial()
        if self._repeat_state != "active":
            raise GripperError("No healthy repeated grasp session to finish")
        self._repeat_state = "finishing"
        try:
            self._wait_motion(self._repeat_last_started, health_check)
            position = self.read_position(health_check=health_check) if self.config.feedback else None
            self._check_health(health_check)
        except BaseException:
            self._repeat_state = "failed"
            raise
        self._motion_pending = False
        self._clear_repeated_grasp()
        return position

    def stop(self):
        """Best-effort hold using a fresh position. Never stop groups or unload.

        This protocol has no documented individual-motion STOP. If readback
        fails, do not invent a position or release torque: report the failure.
        """
        self._require_serial()
        self._clear_repeated_grasp()
        try:
            position = self._read_position_until(self._clock() + self._STOP_READ_S, None)
            if not 350 <= position <= 700:
                raise GripperError(f"Position {position} is outside the safe hold range 350..700")
            self._motion_pending = True
            self._write(self._MOVE, self._move_parameters(position, 20))
            self._wait_until(self._clock() + self._move_wire_time() + 0.020, None)
            self._motion_pending = False
        except GripperError as exc:
            raise GripperError(f"Cannot guarantee gripper stop; no automatic unload: {exc}") from exc

    def unload(self):
        """Explicit torque release only; never called by close or cancellation."""
        self._clear_repeated_grasp()
        self._write(self._UNLOAD, bytes((1, self.config.servo_id)))
        # Once release has been submitted, cancellation must not send a hold
        # that would load the servo again. Allow line transmission plus the
        # user's 100 ms controller-processing wait before the port is closed.
        self._motion_pending = False
        self._wait_until(self._clock() + 6 * 10 / self.config.baudrate + 0.100, None)

    def close(self):
        """Close UART only. The servo retains its current command/torque state."""
        self._clear_repeated_grasp()
        serial_port, self._serial = self._serial, None
        self._rx.clear()
        if serial_port is not None:
            try:
                serial_port.close()
            except Exception as exc:
                raise GripperError(f"Cannot close gripper UART: {exc}") from exc
