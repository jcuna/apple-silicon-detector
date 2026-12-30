"""Run in Frigate with the fork's replay helpers and staged Mac workers only."""

import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from compare_workers import connect
from profile_parallel import call, collect, reference


def validate_faces(primary):
    import frigate.embeddings  # noqa: F401
    import zmq
    from frigate.config import FaceRecognitionConfig
    from frigate.data_processing.common.face import model
    from frigate.data_processing.common.face.reference_cache import ReferenceCache
    from frigate.data_processing.real_time.face import FaceRealTimeProcessor

    if not __debug__:
        raise RuntimeError("Requires assertions")
    cv2.setLogLevel(0)
    cv2.setNumThreads(4)
    cfg = FaceRecognitionConfig(enabled=True, model_size="large")
    rec = model.ArcFaceRecognizer(SimpleNamespace(face_recognition=cfg))
    with patch.object(ReferenceCache, "finish", lambda *args: None):
        deadline = time.monotonic() + 180
        rec.build()
        while rec.model_builder_queue is not None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
            rec.build()
    assert rec.mean_embs and rec._native is not None
    original = zmq.Socket.connect
    with patch.object(
        zmq.Socket,
        "connect",
        lambda sock, url: original(sock, "tcp://host.docker.internal:15556"),
    ):
        rec._native.connect()
    assert rec._native.compact
    embed = rec._native.embed
    outputs = []

    def checked(*args):
        vector = embed(*args)
        assert vector is not None, "ArcFace fell back during replay"
        outputs.append(vector.tobytes())
        return vector

    rec._native.embed = checked
    proc = FaceRealTimeProcessor.__new__(FaceRealTimeProcessor)
    proc.face_config = cfg
    paths = sorted(Path(model.FACE_DIR).glob("*/*.webp"))
    random.Random(42).shuffle(paths)
    assert paths
    samples = collect(64)
    expected = reference(samples, primary)
    counts, timings = defaultdict(int), defaultdict(list)
    recognized = 0

    def drive(port, ready, stop):
        with connect(port) as sock:
            n = 0
            while not stop.is_set():
                index = (port + n) % len(samples)
                assert call(sock, samples[index]) == expected[index]
                n += 1
                ready.set()
            return n

    for offset in range(0, len(paths), 48):
        images = [cv2.imread(str(p)) for p in paths[offset : offset + 48]]
        assert all(im is not None for im in images)
        results = {}
        for lanes in [1, 2] if offset // 48 % 2 == 0 else [2, 1]:
            stop = Event()
            history = []
            observations = []
            with ThreadPoolExecutor(lanes) as pool:
                ready = [Event() for _ in range(lanes)]
                tasks = [
                    pool.submit(drive, port, ready[i], stop)
                    for i, port in enumerate([primary, 15557][:lanes])
                ]
                try:
                    assert all(event.wait(5) for event in ready)
                    for j, image in enumerate(images):
                        outputs.clear()
                        start = time.monotonic()
                        name, score = rec.classify(image)
                        timings[lanes].append((time.monotonic() - start) * 1000)
                        assert len(outputs) == 1
                        if j % 12 == 0:
                            history.clear()
                        history.append(
                            (
                                "unknown" if score <= cfg.unknown_score else name,
                                score,
                                image.shape[0] * image.shape[1],
                            )
                        )
                        observations.append(
                            (outputs[0], name, score, proc.weighted_average(history))
                        )
                finally:
                    stop.set()
                for task in tasks:
                    counts[lanes] += task.result()
            results[lanes] = observations
        assert results[1] == results[2], "Embedding, label, confidence or vote changed"
        recognized += sum(row[2] > cfg.unknown_score for row in results[1])
    assert recognized > 0
    print("Matching face pairs, above threshold", len(paths), recognized)
    for n in [1, 2]:
        print(
            "YOLO lanes, matched calls, face p50/p95/p99 ms",
            n,
            counts[n],
            np.percentile(timings[n], [50, 95, 99]).round(2).tolist(),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=int, choices=(15555, 15558), default=15555)
    validate_faces(parser.parse_args().primary)
