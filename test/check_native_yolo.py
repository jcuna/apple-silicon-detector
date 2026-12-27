"""Compare raw outputs on uint8 NCHW samples streamed from Frigate over stdin."""

import argparse
import sys
from pathlib import Path

import numpy as np


def check(release, stream):
    if not __debug__:
        raise RuntimeError("Run with output assertions enabled")
    sys.path.insert(0, str(release / "detector"))
    from model_util import post_process_yolo
    from native_yolo import INPUT, NativeYolo
    from zmq_onnx_client import ZmqOnnxClient

    path = release / "models/yolo.onnx"
    client = ZmqOnnxClient(model_path=str(path))
    reference = client.session
    assert "CoreMLExecutionProvider" in reference.get_providers()
    candidate = NativeYolo(reference, path)
    count = positives = empty = 0
    classes = set()
    size = int(np.prod(INPUT))
    while data := stream.read(size):
        if len(data) != size:
            raise ValueError("Truncated frame")
        pixels = np.frombuffer(data, np.uint8).reshape(INPUT).astype(np.float32) / 255
        inputs = {"images": pixels}
        a = reference.run(None, inputs)
        b = candidate.run(None, inputs)
        assert candidate.last_native
        assert a[0].shape == b[0].shape and a[0].dtype == b[0].dtype
        assert a[0].tobytes() == b[0].tobytes(), f"Raw output mismatch at input {count}"
        original = post_process_yolo(a, 640, 640)
        direct = post_process_yolo(b, 640, 640)
        assert original.tobytes() == direct.tobytes(), (
            f"Detection mismatch at input {count}"
        )
        ids = direct[direct[:, 1] > 0, 0]
        classes.update(ids.tolist())
        positives += len(ids)
        empty += int(not len(ids))
        count += 1
    assert count and positives, "Need nonempty examples"
    print(
        f"{count} identical raw tensors and detection arrays, {positives} positives across {len(classes)} classes, {empty} empty results"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    check(parser.parse_args().release.resolve(), sys.stdin.buffer)
