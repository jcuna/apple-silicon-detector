import plistlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "macos"))
import stage_secondary as secondary  # noqa: E402


class TestSecondary(unittest.TestCase):
    def test_stage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            primary = root / "primary"
            release = root / "parallel"
            (primary / "models").mkdir(parents=True)
            shutil.copytree(secondary.SOURCE / "detector", primary / "detector")
            model = primary / "models/yolo.onnx"
            model.write_bytes(b"same weights")
            spec = secondary.agent(primary, root, None, "detector", False)
            env = spec["EnvironmentVariables"]
            env["DETECTOR_METRICS_SOCKET"] = "events.sock"
            plist = primary / "com.smarthome.detector.plist"
            plist.write_bytes(plistlib.dumps(spec))
            secondary.stage(release, primary, root)
            self.assertEqual(
                list((release / "models").iterdir()), [release / "models/yolo.onnx"]
            )
            self.assertEqual(
                (release / "models/yolo.onnx").read_bytes(), model.read_bytes()
            )
            for suffix, port in [("", "5557"), (".test", "15557")]:
                label = secondary.LABEL + suffix
                job = plistlib.loads((release / (label + ".plist")).read_bytes())
                self.assertEqual(job["Label"], label)
                self.assertEqual(job["ProgramArguments"][-1], port)
                self.assertTrue(job["KeepAlive"] and job["RunAtLoad"])
                self.assertEqual(
                    job["EnvironmentVariables"]["DETECTOR_METRICS_SOCKET"],
                    "events.sock" + suffix,
                )
            with self.assertRaises(FileExistsError):
                secondary.stage(release, primary, root)
            env["FRIGATE_NATIVE_YOLO"] = "1"
            plist.write_bytes(plistlib.dumps(spec))
            with self.assertRaises(ValueError):
                secondary.stage(root / "native", primary, root)
            del env["FRIGATE_NATIVE_YOLO"]
            plist.write_bytes(plistlib.dumps(spec))
            (primary / "detector/model_util.py").write_text("# changed")
            with self.assertRaises(ValueError):
                secondary.stage(root / "changed", primary, root)
            self.assertFalse((root / "changed").exists())
