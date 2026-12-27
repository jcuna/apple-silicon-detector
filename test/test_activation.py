"""Test the launchd handoff without touching the logged-in user's jobs."""

import plistlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "macos"))
import activate_workers as manager  # noqa: E402


class SwitchTests(unittest.TestCase):
    def test_bootstrap_retries_only_transient_errors(self):
        target = Path("worker.plist")
        busy = subprocess.CompletedProcess([], 5, stderr="busy")
        ready = subprocess.CompletedProcess([], 0)
        failed = subprocess.CompletedProcess([], 1, stderr="invalid job")
        with (
            patch.object(manager.time, "sleep") as sleep,
            patch.object(
                manager.subprocess, "run", side_effect=[busy, ready, failed]
            ) as run,
        ):
            manager.bootstrap(target)
            sleep.assert_called_once_with(0.25)
            with self.assertRaisesRegex(RuntimeError, "invalid job"):
                manager.bootstrap(target)
            self.assertEqual(run.call_count, 3)
        with (
            patch.object(manager.time, "sleep"),
            patch.object(manager.subprocess, "run", return_value=busy) as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                manager.bootstrap(target)
            self.assertEqual(run.call_count, 6)

    def test_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "candidate"
            live = Path(tmp) / "agents"
            backup = Path(tmp) / "backup"
            a, b = manager.JOBS
            for root in (source, live):
                root.mkdir()
                for label in manager.JOBS:
                    spec = {
                        "Label": label,
                        "KeepAlive": True,
                        "ProgramArguments": [sys.executable, "-B", "-u", __file__],
                        "WorkingDirectory": str(root),
                    }
                    (root / (label + ".plist")).write_bytes(plistlib.dumps(spec))
            with (
                patch.object(manager, "AGENTS", live),
                patch.object(
                    manager, "switch", side_effect=[None, TimeoutError(), None, None]
                ) as switch,
            ):
                with self.assertRaises(TimeoutError):
                    manager.activate(source, backup)
                self.assertEqual(
                    switch.call_args_list,
                    [
                        call(source, a),
                        call(source, b),
                        call(backup, b),
                        call(backup, a),
                    ],
                )
                for path in live.iterdir():
                    self.assertEqual(
                        path.read_bytes(), (backup / path.name).read_bytes()
                    )
                with self.assertRaises(FileExistsError):
                    manager.activate(source, backup)
                self.assertEqual(switch.call_count, 4)


if __name__ == "__main__":
    unittest.main()
