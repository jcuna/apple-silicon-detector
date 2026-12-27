"""Offline protocol and LaunchAgent tests. No model, Mac or cameras required."""

import json
import plistlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import zmq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "detector"), str(ROOT / "macos")]
import arcface_server as face  # noqa: E402
import stage_workers  # noqa: E402
from zmq_onnx_client import ZmqOnnxClient  # noqa: E402


class WorkerTests(unittest.TestCase):
    def test_transports(self):
        client = ZmqOnnxClient.__new__(ZmqOnnxClient)
        pixels = np.arange(3 * 640 * 640, dtype=np.uint8).reshape(1, 3, 640, 640)
        expected = pixels.astype(np.float32) / 255
        for compact in (False, True):
            data = pixels if compact else expected
            header = dict(
                shape=data.shape, dtype=data.dtype.name, normalize_uint8=compact
            )
            actual, _ = client._decode_request(
                [json.dumps(header).encode(), zmq.Frame(data).buffer]
            )
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_embedding_output(self):
        session = Mock()
        data = np.zeros(face.SHAPE, np.float32)
        vector = np.ones((1, 512), np.float32)
        session.run.return_value = [vector]
        self.assertEqual(face.infer(session, data), vector.tobytes())
        for bad in (vector.T, vector.astype(np.float64), vector * np.nan):
            session.run.return_value = [bad]
            with self.assertRaises(ValueError):
                face.infer(session, data)

    def test_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp)
            cache = library / "cache"
            keys = library / "host"
            release = library / "release with spaces"
            client = cache / "arcface-client"
            face.prepare(keys, client)
            self.assertFalse((client / "server.key_secret").exists())
            self.assertFalse((keys / "client.key_secret").exists())
            with self.assertRaises(FileExistsError):
                face.prepare(keys, client)
            (cache / "facedet").mkdir()
            (cache / "yolo.onnx").write_bytes(b"yolo")
            (cache / "facedet/arcface.onnx").write_bytes(b"face")
            stage_workers.stage(release, cache, keys, library)
            with self.assertRaises(FileExistsError):
                stage_workers.stage(release, cache, keys, library)
            self.assertFalse(list(release.rglob("*.key_secret")))
            ports = set()
            for path in release.glob("*.plist"):
                spec = plistlib.loads(path.read_bytes())
                self.assertEqual(path.stem, spec["Label"])
                self.assertTrue(spec["RunAtLoad"] and spec["KeepAlive"])
                args = spec["ProgramArguments"]
                self.assertEqual(args[0], sys.executable)
                self.assertTrue(Path(args[3]).is_file())
                self.assertEqual(".test" in path.name, int(args[-1]) > 10000)
                ports.add(int(args[-1]))
            self.assertEqual(ports, {5555, 5556, 15555, 15556})


if __name__ == "__main__":
    unittest.main()
