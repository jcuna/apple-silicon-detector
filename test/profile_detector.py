"""Compare YOLO workers at matched idle intervals via Docker Desktop."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from compare_workers import connect, objects


def predict(sock, rgb, profile, *, native=None):
    start = time.perf_counter_ns()
    planes = np.empty((1, 3, 640, 640), np.uint8)
    cv2.split(rgb, list(planes[0]))
    transformed = time.perf_counter_ns()
    header = dict(
        shape=planes.shape,
        dtype="uint8",
        normalize_uint8=True,
        model_type="yologeneric",
    )
    if profile:
        header["timing_v1"] = True
    sock.send_multipart([json.dumps(header).encode(), memoryview(planes)], copy=False)
    if not sock.poll(3000):
        raise TimeoutError(f"No reply from {sock.last_endpoint!r}")
    raw, data = sock.recv_multipart()
    meta = json.loads(raw)
    result = np.frombuffer(data, "<f4").reshape(20, 6)
    end = time.perf_counter_ns()
    assert meta["shape"] == [20, 6] and meta["dtype"] == "float32"
    assert np.isfinite(result).all() and "error" not in meta
    if profile and native is not None:
        assert meta.get("native_coreml", False) is native, (
            "Unexpected inference backend"
        )
    layout = transformed - start
    local = meta.get("timing_v1")
    if not profile:
        assert local is None
        return data, None
    assert local is not None, "Use the instrumented build on the test port"
    stages = [local[k] for k in ("decode_ns", "model_ns", "post_ns")]
    residual = end - transformed - sum(stages)
    assert residual >= 0
    return data, np.array([end - start, layout, *stages, residual]) / 1e6


def contention(detector, face, inputs, expected, passes, native=None):
    with Path("/config/model_cache/facedet/arcface.onnx").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").digest()
    tensor = (
        np.random.default_rng(65).uniform(-1, 1, (1, 3, 112, 112)).astype(np.float32)
    )
    request = digest + tensor.tobytes()
    face.send(request)
    vector = face.recv()
    assert len(vector) == 2048
    rows = defaultdict(list)
    for i in range(len(inputs) * passes):
        j = i % len(inputs)
        for overlap in (i % 2, 1 - i % 2):
            time.sleep(0.05)
            if overlap:
                face.send(request)
            output, timing = predict(detector, inputs[j], True, native=native)
            if overlap:
                reply = face.recv()
                assert reply == vector
            assert output == expected[j]
            rows[overlap].append(timing)
    for overlap, samples in rows.items():
        print(
            "ArcFace overlap",
            bool(overlap),
            "n",
            len(samples),
            "total layout decode model post residual median/p95 ms",
            np.percentile(samples, [50, 95], axis=0).round(3).tolist(),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ports", type=int, nargs="+", default=[15555])
    parser.add_argument("--gaps", type=int, nargs="+", default=[0, 70, 200, 600])
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument(
        "--contention",
        action="store_true",
        help="Also submit synthetic requests to the test ArcFace worker on 15556",
    )
    parser.add_argument(
        "--native-port",
        type=int,
        help="Require native timing replies only from this worker",
    )
    args = parser.parse_args()
    if args.native_port is not None and args.native_port not in args.ports:
        parser.error("--native-port must be one of --ports")
    if not __debug__:
        parser.error("Output checks require running Python without -O")
    if any(p in (5555, 5556, 15556) or not 1 <= p <= 65535 for p in args.ports):
        parser.error("Use staged detector ports only")
    if len(set(args.ports)) != len(args.ports):
        parser.error("Provide distinct detector ports")
    if args.passes < 1 or any(gap < 0 for gap in args.gaps):
        parser.error("Use at least one pass and nonnegative gaps")
    inputs = [
        np.frombuffer(buf, np.uint8).reshape(3, 640, 640).transpose(1, 2, 0).copy()
        for _, buf in objects()
    ]
    assert inputs
    with ExitStack() as stack:
        reference = stack.enter_context(connect(5555))
        expected = [predict(reference, x, False)[0] for x in inputs]
        positives = sum(
            np.count_nonzero(np.frombuffer(r, "<f4").reshape(20, 6)[:, 1])
            for r in expected
        )
        assert positives
        print("inputs", len(inputs), "detections", positives, flush=True)
        sockets = {port: stack.enter_context(connect(port)) for port in args.ports}

        def backend(port):
            return None if args.native_port is None else args.native_port == port

        for port, sock in sockets.items():
            for i in range(5):
                j = i % len(inputs)
                output, _ = predict(sock, inputs[j], bool(i % 2), native=backend(port))
                assert output == expected[j]
        if args.contention:
            face = stack.enter_context(connect(15556))
            contention(
                sockets[args.ports[0]],
                face,
                inputs,
                expected,
                args.passes,
                backend(args.ports[0]),
            )
        stats = defaultdict(list)
        for gap in args.gaps:
            for i in range(len(inputs) * args.passes):
                j = i % len(inputs)
                ports = list(sockets)
                offset = i % len(ports)
                ports = ports[offset:] + ports[:offset]
                for port in ports:
                    if gap:
                        time.sleep(gap / 1000)
                    result, metrics = predict(
                        sockets[port], inputs[j], True, native=backend(port)
                    )
                    assert result == expected[j], (
                        f"Output mismatch at sample {j}, port {port}"
                    )
                    stats[gap, port].append(metrics)
            for port in sockets:
                rows = stats[gap, port]
                print(
                    "gap",
                    gap,
                    "port",
                    port,
                    "n",
                    len(rows),
                    "total layout decode model post residual",
                    "mean",
                    np.round(np.mean(rows, axis=0), 3).tolist(),
                    "median/p95",
                    np.round(np.percentile(rows, [50, 95], axis=0), 3).tolist(),
                    flush=True,
                )


if __name__ == "__main__":
    main()
