"""In-memory protocol demo, NOT a motor/robot physics or camera simulator."""
from __future__ import annotations

import math
import threading
import time

from .protocol import Frame, StreamDecoder, encode


class SimulatedSerial:
    """Host transport fixture with startup positioning already completed.

    Boot timing is covered by the native C harness, not this endpoint.
    """
    def __init__(self, *args, timeout=0.05, feedback=False, **kwargs):
        self.timeout = timeout
        self.feedback = feedback
        self.state = "STANDBY"
        self.fault = "NONE"
        self.last_seq = 0
        self.active_seq = 0
        self.writes: list[Frame] = []
        self.drop_responses: set[str] = set()
        self._decoder = StreamDecoder()
        self._buffer = bytearray()
        self._lock = threading.Condition()
        self._closed = False
        self._suppress_response = False

    def _respond(self, seq, kind, *fields):
        if self._suppress_response:
            return
        self._buffer.extend(encode(Frame(seq, kind, tuple(str(x) for x in fields))))
        self._lock.notify_all()

    def write(self, data):
        with self._lock:
            if self._closed:
                raise OSError("simulation closed")
            for f in self._decoder.feed(data):
                self.writes.append(f)
                # Execute the command even when its reply is lost. Timeout
                # tests must model an uncertain outcome, not a rejected write.
                self._suppress_response = f.kind in self.drop_responses
                if f.kind in {"HELLO", "STATUS"}:
                    self._respond(f.seq, "STATUS", self.state, 0, self.fault, 1, self.last_seq)
                    continue
                if f.seq <= self.last_seq and f.kind != "STOP":
                    self._respond(f.seq, "ERR", "REPLAY", self.state)
                    continue
                if f.kind == "PING" and not f.fields:
                    self._respond(f.seq, "ACK", self.state)
                elif f.kind in {"STOP", "DISARM"} and not f.fields:
                    self.state = "STOPPED" if f.kind == "STOP" else "DISARMED"
                    self.fault = "NONE"
                    self._respond(f.seq, "DONE", self.state)
                elif f.kind == "STANDBY" and self.state in {"READY", "STANDBY"} and not f.fields:
                    self.state = "STANDBY"
                    self._respond(f.seq, "ACK", self.state)
                    self._respond(f.seq, "DONE", self.state)
                elif f.kind == "ARM" and self.state == "STANDBY" and not f.fields:
                    self._respond(f.seq, "ACK", "ARMING")
                    self.state = "READY"
                    self._respond(f.seq, "DONE", self.state)
                elif f.kind == "ARM" and self.state == "DISARMED" and not f.fields:
                    self._respond(f.seq, "ERR", "REFERENCE_REQUIRED", self.state)
                    continue
                elif f.kind == "READ_ENCODERS" and self.state in {"DISARMED", "STANDBY"} and not f.fields:
                    self._respond(f.seq, "ACK", self.state)
                    for axis, bus, can_id in ((0, 2, 321), (1, 1, 321), (2, 1, 322), (3, 1, 323)):
                        self._respond(f.seq, "ENCODER", axis, bus, can_id, "9200000000000000", 0, "SIGNED56")
                    self._respond(f.seq, "DONE", self.state)
                elif f.kind == "MOVE" and self.state == "READY" and len(f.fields) == 4:
                    try:
                        x, y, z, age = map(float, f.fields)
                        if not all(math.isfinite(v) for v in (x, y, z, age)) or z <= 0 or not 0 <= age <= 2000:
                            raise ValueError()
                    except ValueError:
                        self._respond(f.seq, "ERR", "BAD_ARGUMENT", self.state)
                        continue
                    self._respond(f.seq, "ACK", "MOVING")
                    self.state = "AT_TARGET" if self.feedback else "SEQUENCE_DONE"
                    self._respond(f.seq, "DONE", self.state)
                elif f.kind == "RETURN" and self.state in {"AT_TARGET", "SEQUENCE_DONE"} and not f.fields:
                    self._respond(f.seq, "ACK", "RETURNING")
                    self.state = "READY"
                    self._respond(f.seq, "DONE", self.state)
                else:
                    self._respond(f.seq, "ERR", "BAD_STATE", self.state)
                    continue
                self.last_seq = max(self.last_seq, f.seq)
            self._suppress_response = False
        return len(data)

    def read(self, size=1):
        with self._lock:
            if not self._buffer and not self._closed:
                self._lock.wait(self.timeout)
            data = bytes(self._buffer[:size])
            del self._buffer[:size]
            return data

    def close(self):
        with self._lock:
            self._closed = True
            self._lock.notify_all()


def demo():
    from .client import RobotClient
    serial = SimulatedSerial()
    print("SIMULATION ONLY: no camera, CAN bus or mechanical model is connected.")
    with RobotClient("simulation", serial_factory=lambda *a, **k: serial) as client:
        print("status:", client.status())
        print("arm:", client.arm_reference(confirmed=True))
        print("move:", client.move_camera_mm((-131.0, 135.0, 675.0), 20))
        print("return:", client.return_to_reference())
        print("standby:", client.standby())
    print("Wire trace:")
    for frame in serial.writes:
        print(encode(frame).decode().strip())
