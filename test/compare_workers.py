"""Replay in memory inside Frigate against live and staged Mac workers."""

import hashlib
import json
import random
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import zmq
from zmq.auth import load_certificate


def connect(port):
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.linger = 0
    sock.rcvtimeo = sock.sndtimeo = 2000
    if port in (5556, 15556):
        keys = Path("/config/model_cache/arcface-client")
        public, secret = load_certificate(str(keys / "client.key_secret"))
        sock.curve_publickey = public
        sock.curve_secretkey = secret
        sock.curve_serverkey = load_certificate(str(keys / "server.key"))[0]
    sock.connect(f"tcp://host.docker.internal:{port}")
    return sock


def fetch(path):
    with urllib.request.urlopen(
        "http://127.0.0.1:5000/api/" + path, timeout=5
    ) as response:
        return response.read()


def compare(name, port, samples):
    timings = [[], []]
    positives = 0
    with connect(port) as live, connect(port + 10000) as candidate:
        sockets = [live, candidate]
        for i, frames in enumerate(samples):
            results = []
            for index in (0, 1) if i % 2 else (1, 0):
                sock = sockets[index]
                start = time.perf_counter()
                sock.send_multipart(frames)
                try:
                    reply = sock.recv_multipart()
                except zmq.Again as err:
                    raise TimeoutError(
                        f"{name} worker {index} timed out at sample {i}"
                    ) from err
                timings[index].append((time.perf_counter() - start) * 1000)
                if port == 5555:
                    header, data = reply
                    assert json.loads(header)["shape"] == [20, 6]
                    vector = np.frombuffer(data, "<f4").reshape(20, 6)
                    if index == 1:
                        positives += np.count_nonzero(vector[:, 1])
                else:
                    (data,) = reply
                    vector = np.frombuffer(data, "<f4")
                    assert vector.shape == (512,) and np.linalg.norm(vector) > 0
                assert np.isfinite(vector).all()
                results.append(data)
            assert results[0] == results[1], f"{name} output changed at sample {i}"
        if port == 5555:
            assert positives > 0, "Need nonempty detections"
            print("Detections", positives)
            candidate.send_json({"model_request": True, "model_name": "yolo.onnx"})
            status = candidate.recv_json()
            assert status["model_loaded"] and status["normalize_uint8"]
        else:
            for message in (b"", bytes(32 + 112 * 112 * 3 * 4)):
                candidate.send(message)
                assert candidate.recv() == b""
    assert timings[0]
    print(
        name,
        "identical pairs",
        len(timings[0]),
        "live and staged median/p95 ms",
        np.round(np.percentile(timings, [50, 95], axis=1).T, 2).tolist(),
        flush=True,
    )


def objects(limit=32):
    count = 0
    for event in json.loads(fetch("events?limit=150&include_thumbnails=0")):
        if event["label"] not in {"car", "person", "cat", "dog", "bird"}:
            continue
        try:
            image = cv2.imdecode(
                np.frombuffer(fetch(f"events/{event['id']}/thumbnail.jpg"), np.uint8),
                cv2.IMREAD_COLOR,
            )
        except urllib.error.HTTPError:
            continue
        if image is None:
            continue
        pixels = cv2.resize(image, (640, 640))[:, :, ::-1].transpose(2, 0, 1)[None]
        header = dict(
            shape=pixels.shape,
            dtype="uint8",
            normalize_uint8=True,
            model_type="yologeneric",
        )
        yield [json.dumps(header).encode(), pixels.tobytes()]
        count += 1
        if count == limit:
            return


def faces():
    import frigate.embeddings  # noqa: F401
    from frigate.config import FaceRecognitionConfig
    from frigate.data_processing.common.face import model

    config = FaceRecognitionConfig(enabled=True, model_size="large")
    rec = model.ArcFaceRecognizer(SimpleNamespace(face_recognition=config))
    with Path("/config/model_cache/facedet/arcface.onnx").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").digest()
    paths = sorted(Path(model.FACE_DIR).glob("*/*.webp"))
    random.Random(42).shuffle(paths)
    for path in paths:
        image = cv2.imread(str(path))
        if image is not None:
            aligned = rec.align_face(image, image.shape[1], image.shape[0])
            tensor = rec.face_embedder._preprocess_inputs([aligned])[0]["data"]
            yield [digest + tensor.tobytes()]


if __name__ == "__main__":
    cv2.setLogLevel(0)
    compare("YOLO", 5555, objects())
    compare("ArcFace", 5556, faces())
