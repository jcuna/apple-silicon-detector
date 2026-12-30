"""Replay the same bounded backlog on staging ports inside Frigate."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import cv2
import numpy as np
from compare_workers import connect, fetch, objects


def collect(limit):
    samples = list(objects(limit))
    assert len(samples) >= 8, "Need at least eight recent events"
    header = samples[0][0]
    for cam, values in json.loads(fetch("stats"))["cameras"].items():
        if values["camera_fps"] > 0:
            image = cv2.imdecode(
                np.frombuffer(fetch(cam + "/latest.jpg"), np.uint8), cv2.IMREAD_COLOR
            )
            pixels = cv2.resize(image, (640, 640))[:, :, ::-1].transpose(2, 0, 1)
            samples.append([header, pixels.tobytes()])
    samples.append([header, bytes(3 * 640 * 640)])
    for sample in samples:
        sample[0] = json.dumps(dict(json.loads(sample[0]), timing_v1=True)).encode()
    return samples


def call(sock, sample):
    sock.send_multipart(sample, copy=False)
    raw, data = sock.recv_multipart()
    header = json.loads(raw)
    assert "error" not in header and header["shape"] == [20, 6]
    assert header["dtype"] == "float32" and header["timing_v1"]["model_ns"] > 0
    vector = np.frombuffer(data, "<f4").reshape(20, 6)
    assert np.isfinite(vector).all()
    return data


def reference(samples, port):
    with connect(port) as sock:
        replies = [call(sock, sample) for sample in samples]
    positives = sum(np.count_nonzero(np.frombuffer(r, "<f4")[1::6]) for r in replies)
    assert positives > 0, "Need positive detections"
    print("Reference inputs and detections", len(samples), positives, flush=True)
    return replies


def replay(ports, samples, expected, count, offset=0):
    # Saturate one or two workers, then estimate response age for eight
    # continuously waiting cameras. This is not a live queue measurement.
    barrier = Barrier(len(ports), timeout=10)
    requests = iter(range(count))
    started = time.perf_counter
    done = [None] * count

    def run(port):
        with connect(port) as sock:
            sock.send_json({"model_request": True, "model_name": "yolo.onnx"})
            status = sock.recv_json()
            assert status["model_loaded"] and status["normalize_uint8"]
            for index in (0, len(samples) - 1, 1):
                assert call(sock, samples[index]) == expected[index]
            barrier.wait()
            t0 = started()
            calls = []
            for j in requests:
                index = (offset + j) % len(samples)
                t = started()
                reply = call(sock, samples[index])
                done[j] = started()
                assert reply == expected[index], (port, index)
                calls.append((done[j] - t) * 1000)
            return t0, calls

    with ThreadPoolExecutor(len(ports)) as pool:
        results = list(pool.map(run, ports))
    assert all(calls for _, calls in results) and all(done)
    start = min(t for t, _ in results)
    times = [ms for _, values in results for ms in values]
    # Under a continuously nonempty FIFO the next job arrives whenever
    # one of the eight in-flight requests completes, even out of order.
    previous = [start] * 8 + sorted(done)
    ages = [(t - previous[i]) * 1000 for i, t in enumerate(done)]
    return count / (max(done) - start), times, ages


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep accuracy assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--primary", type=int, choices=(15555, 15558), default=15555)
    args = parser.parse_args()
    cv2.setLogLevel(0)
    samples = collect(args.limit)
    expected = reference(samples, args.primary)
    modes = {"serial": [args.primary], "parallel": [args.primary, 15557]}
    for i in range(args.rounds):
        for name in list(modes) if i % 2 == 0 else reversed(modes):
            t = time.time()
            rate, times, ages = replay(modes[name], samples, expected, args.count, i)
            print(
                json.dumps(
                    dict(
                        mode=name,
                        start=round(t, 2),
                        end=round(time.time(), 2),
                        n=len(times),
                        rate=round(rate, 2),
                        rtt=np.percentile(times, [50, 95]).round(2).tolist(),
                        backlog8=np.percentile(ages, [50, 95]).round(2).tolist(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
