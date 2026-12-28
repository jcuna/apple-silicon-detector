"""Best-effort local timing events. No image, detection or embedding payloads."""

import os
import socket
import struct
import time

PACKET = struct.Struct("!BQQQQ")


class Reporter:
    def __init__(self, kind):
        self.kind = kind
        self.path = os.getenv("DETECTOR_METRICS_SOCKET")
        self.sock = None
        self.retry_at = 0
        if self.path:
            try:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                self.sock.setblocking(False)
            except OSError:
                self.sock = None

    def emit(self, start, decode, model, post):
        if self.sock is None or start < self.retry_at:
            return
        try:
            self.sock.sendto(
                PACKET.pack(self.kind, start, decode, model, post), self.path
            )
        except (OSError, struct.error, ValueError):
            # No queue, locks, disk writes or retries on the inference path.
            self.retry_at = time.perf_counter_ns() + 2_000_000_000
