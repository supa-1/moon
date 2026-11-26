"""Local, session-bound motion permission. This module has no hardware imports."""
from __future__ import annotations

import json
import math
import socket


class TaskInterlock:
    def __init__(self, session, timeout_s=0.35):
        self.session = session
        self.timeout_s = timeout_s
        self.sequence = -1
        self.received = None
        self.allowed = False

    def receive(self, payload, now):
        try:
            packet = json.loads(payload)
            stamp = packet['monotonic_s']
            seq = packet['seq']
            if (packet.get('schema') != 'bpx-task-lease-v1' or
                    packet.get('session') != self.session or
                    type(seq) is not int or seq <= self.sequence or
                    type(packet.get('allow_navigation')) is not bool or
                    type(stamp) not in (int, float) or not math.isfinite(stamp) or
                    not 0 <= now-stamp <= self.timeout_s):
                return False
            self.sequence, self.received = seq, now
            self.allowed = packet['allow_navigation']
            return True
        except (ValueError, KeyError, TypeError, UnicodeError, RecursionError):
            return False

    def is_allowed(self, now):
        return (self.allowed and self.received is not None and
                0 <= now-self.received <= self.timeout_s)

    def snapshot(self, now):
        return dict(required=True, allowed=self.is_allowed(now), seq=self.sequence,
                    age_s=None if self.received is None else max(0., now-self.received))

    def gate(self, snapshot, now):
        if self.is_allowed(now):
            return snapshot
        result = dict(snapshot)
        result.update(ready=False, sdk_forward=0., sdk_yaw=0.,
                      requested_vx_mps=0., requested_wz_rps=0., reason='task_interlock_hold')
        return result


def drain(sock, lease, now):
    for _ in range(64):
        try:
            data, peer = sock.recvfrom(2048)
        except (BlockingIOError, InterruptedError):
            break
        if peer[0] == '127.0.0.1':
            lease.receive(data, now)


def open_receiver(port):
    channel = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        channel.bind(('127.0.0.1', port))
        channel.setblocking(False)
        return channel
    except BaseException:
        channel.close()
        raise
