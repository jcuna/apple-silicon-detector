import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "macos"))
import console  # noqa: E402


class ConsoleSwitchTest(unittest.TestCase):
    def test_bootout_waits_for_label(self):
        with (
            patch.object(console, "loaded", side_effect=[True, True, True, False]),
            patch.object(console.time, "sleep") as sleep,
            patch.object(console.subprocess, "run") as run,
        ):
            console.stop()
            run.assert_called_once_with(
                ["launchctl", "bootout", console.JOB], check=True
            )
            self.assertEqual(sleep.call_count, 2)
