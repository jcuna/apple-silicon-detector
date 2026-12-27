"""Exercise opt-in telemetry without a model, a real socket or a Mac."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detector"))
from zmq_onnx_client import ZmqOnnxClient  # noqa: E402


class TimingTests(unittest.TestCase):
    def test_backend_metadata(self):
        client = ZmqOnnxClient.__new__(ZmqOnnxClient)
        client.session = SimpleNamespace(last_native=True)
        result = np.zeros((20, 6), np.float32)
        header, data = client._build_response(result)
        self.assertNotIn("native_coreml", json.loads(header))
        for enabled in (True, False):
            client.session.last_native = enabled
            header, new_data = client._build_response(result, {"model_ns": 1})
            self.assertIs(json.loads(header).get("native_coreml", False), enabled)
            self.assertEqual(data, new_data)

    def test_optional_timing_and_legacy_requests(self):
        receiver = ZmqOnnxClient.__new__(ZmqOnnxClient)
        receiver.socket = Mock()
        receiver.endpoint = "ipc://test"
        receiver.model_ready = True
        receiver.cleanup = Mock()
        receiver.session = Mock()
        receiver.session.get_inputs.return_value = [SimpleNamespace(name="images")]
        predictions = np.zeros((1, 84, 8400), np.float32)
        predictions[0, :5, 2] = [200, 300, 50, 50, 0.9]
        receiver.session.run.return_value = [predictions]
        pixels = np.arange(3 * 64 * 64, dtype=np.uint8).reshape(1, 3, 64, 64)
        requests = []
        snapshots = []

        def run(_, inputs):
            snapshots.append(inputs["images"].copy())
            return [predictions]

        receiver.session.run.side_effect = run
        for value, enabled in [
            (pixels, True),
            (255 - pixels, False),
            (pixels.astype(np.float32) / 255, False),
        ]:
            header = dict(
                dtype=value.dtype.name,
                shape=value.shape,
                model_type="yologeneric",
                normalize_uint8=value.dtype == np.uint8,
            )
            if enabled:
                header["timing_v1"] = True
            requests.append([zmq.Frame(json.dumps(header).encode()), zmq.Frame(value)])
        receiver.socket.recv_multipart.side_effect = [*requests, KeyboardInterrupt()]
        receiver.start_server()
        calls = receiver.socket.send_multipart.call_args_list
        self.assertEqual(len(calls), 3)
        outputs = []
        for i, c in enumerate(calls):
            raw, data = c.args[0]
            header = json.loads(raw)
            self.assertEqual("timing_v1" in header, i == 0)
            if i == 0:
                timing = header["timing_v1"]
                self.assertEqual(set(timing), {"decode_ns", "model_ns", "post_ns"})
                self.assertTrue(
                    all(isinstance(n, int) and n >= 0 for n in timing.values())
                )
            outputs.append(data)
        self.assertEqual(outputs[0], outputs[2])
        self.assertGreater(np.frombuffer(outputs[0], np.float32)[1], 0)
        np.testing.assert_array_equal(snapshots[0], snapshots[2])
        np.testing.assert_array_equal(
            snapshots[1], (255 - pixels).astype(np.float32) / 255
        )


if __name__ == "__main__":
    unittest.main()
