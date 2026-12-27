"""Offline guards for the optional CoreML path."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detector"))
import native_yolo as yolo  # noqa: E402


class NativeTests(unittest.TestCase):
    def test_cache_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "yolo.onnx"
            model.write_bytes(b"test")
            (root / "yolo.sha256").write_text(hashlib.sha256(b"test").hexdigest())
            package = root / "cache/1/partition/model/compiled_model.mlmodelc"
            package.mkdir(parents=True)
            source = root / "cache/1/model.txt"
            source.write_text(str(model))
            self.assertEqual(yolo.compiled_program(model), package)
            source.write_text("other")
            with self.assertRaises(ValueError):
                yolo.compiled_program(model)
            source.write_text(str(model))
            model.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                yolo.compiled_program(model)
            model.write_bytes(b"test")
            (root / "cache/1/second/model/compiled_model.mlmodelc").mkdir(parents=True)
            with self.assertRaises(ValueError):
                yolo.compiled_program(model)

    def setUp(self):
        self.baseline = Mock()
        self.data = np.zeros(yolo.INPUT, np.float32)
        self.result = np.zeros(yolo.OUTPUT, np.float32)
        self.baseline.run.return_value = [self.result]
        self.direct = Mock()
        self.direct.run.return_value = self.result.copy()

    def session(self):
        with (
            patch.object(yolo, "CoreML", return_value=self.direct),
            patch.object(yolo, "compiled_program"),
        ):
            return yolo.NativeYolo(self.baseline, Path("yolo.onnx"))

    def test_reject_changed_output(self):
        self.direct.run.return_value[0, 6, 123] = np.nextafter(
            np.float32(0), np.float32(1)
        )
        with self.assertRaises(ValueError):
            self.session()

    def test_fallback(self):
        session = self.session()
        self.baseline.run.reset_mock()
        self.direct.run.reset_mock()
        args = {"images": self.data}
        session.run(None, args)
        self.assertTrue(session.last_native)
        self.baseline.run.assert_not_called()
        self.direct.run.side_effect = RuntimeError("test")
        with self.assertLogs("native_yolo", level="ERROR"):
            self.assertIs(session.run(None, args)[0], self.result)
        self.assertFalse(session.last_native)
        self.assertIs(session.run(None, args)[0], self.result)
        self.assertEqual(self.direct.run.call_count, 2)
        self.assertEqual(self.baseline.run.call_count, 2)

    def test_unsupported_inputs(self):
        session = self.session()
        self.direct.run.reset_mock()
        for data in (
            self.data.astype(np.float16),
            self.data[..., ::-1],
            self.data[..., :20],
        ):
            self.assertIs(session.run(None, {"images": data})[0], self.result)
            self.assertFalse(session.last_native)
        self.direct.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
