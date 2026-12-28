"""The optional dashboard never blocks or requires a connection."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detector"))
from worker_metrics import PACKET, Reporter  # noqa: E402


class ReporterTests(unittest.TestCase):
    @patch("worker_metrics.socket.socket")
    def test_disabled(self, sock):
        with patch.dict(os.environ, DETECTOR_METRICS_SOCKET=""):
            Reporter(1).emit(1, 2, 3, 4)
        sock.assert_not_called()

    @patch("worker_metrics.socket.socket")
    def test_nonblocking_drop_and_retry(self, sock):
        with patch.dict(os.environ, DETECTOR_METRICS_SOCKET="events.sock"):
            reporter = Reporter(2)
        sock.return_value.setblocking.assert_called_once_with(False)
        send = sock.return_value.sendto
        send.side_effect = [FileNotFoundError(), BlockingIOError(), None]
        reporter.emit(1, 2, 3, 4)
        reporter.emit(2, 2, 3, 4)
        self.assertEqual(send.call_count, 1)
        reporter.emit(reporter.retry_at + 1, 2, 3, 4)
        t = reporter.retry_at + 1
        reporter.emit(t, 2, 3, 4)
        self.assertEqual(send.call_count, 3)
        send.assert_called_with(PACKET.pack(2, t, 2, 3, 4), "events.sock")
