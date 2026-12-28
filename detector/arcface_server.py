"""Native macOS worker for the pinned Frigate ArcFace model."""

import argparse
import hashlib
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import zmq
from zmq.auth import create_certificates, load_certificate
from zmq.auth.thread import ThreadAuthenticator

MODEL = bytes.fromhex(
    "ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83"
)
SHAPE = (1, 3, 112, 112)
SIZE = len(MODEL) + 3 * 112 * 112 * 4
COMPACT = b"arcface-u8-v1"
COMPACT_SIZE = len(COMPACT) + len(MODEL) + 3 * 112 * 112


def prepare(host, client):
    """Generate separate credentials. Only public keys cross directories."""
    if host.exists() or client.exists():
        raise FileExistsError("Refusing to replace existing ArcFace keys")
    host.mkdir(mode=0o700, parents=True)
    client.mkdir(mode=0o700, parents=True)
    allowed = host / "allowed"
    allowed.mkdir(mode=0o700)
    create_certificates(str(host), "server")
    create_certificates(str(client), "client")
    shutil.move(host / "server.key", client / "server.key")
    shutil.move(client / "client.key", allowed / "client.key")


def load_model(path):
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as ort

    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").digest() != MODEL:
            raise ValueError("Review ArcFace model change before enabling CoreML")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    provider = "CoreMLExecutionProvider"
    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=[
            (provider, {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
            "CPUExecutionProvider",
        ],
    )
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise RuntimeError("CoreML unavailable")
    infer(session, np.zeros(SHAPE, np.float32))
    return session


def infer(session, data, timing=None):
    result = session.run(None, {"data": data})[0]
    if timing is not None:
        timing.append(time.perf_counter_ns())
    if (
        result.shape != (1, 512)
        or result.dtype != np.float32
        or not np.isfinite(result).all()
    ):
        raise ValueError("Invalid embedding")
    return result.tobytes()


def decode(request):
    """Accept authenticated, model-bound requests in either wire format."""
    if len(request) == COMPACT_SIZE and request.startswith(COMPACT + MODEL):
        pixels = np.frombuffer(request, np.uint8, offset=len(COMPACT) + len(MODEL))
        return pixels.reshape(SHAPE).astype(np.float32) / 127.5 - 1.0
    if len(request) == SIZE and request.startswith(MODEL):
        data = np.frombuffer(request, "<f4", offset=len(MODEL)).reshape(SHAPE)
        if np.isfinite(data).all() and data.min() >= -1 and data.max() <= 1:
            return data
    return None


def serve(host, session, port):
    metrics = None
    if os.getenv("DETECTOR_METRICS_SOCKET"):
        from worker_metrics import Reporter

        metrics = Reporter(2)
    context = zmq.Context.instance()
    auth = ThreadAuthenticator(context)
    auth.start()
    auth.configure_curve(domain="arcface", location=str(host / "allowed"))
    try:
        with context.socket(zmq.REP) as sock:
            sock.linger = 0
            sock.maxmsgsize = (
                SIZE + 256
            )  # Allow CURVE framing before checking plaintext.
            sock.zap_domain = b"arcface"
            public, secret = load_certificate(str(host / "server.key_secret"))
            sock.curve_publickey = public
            sock.curve_secretkey = secret
            sock.curve_server = True
            sock.bind(f"tcp://127.0.0.1:{port}")
            logging.info("ArcFace CoreML ready on loopback")
            while True:
                parts = sock.recv_multipart()
                start = time.perf_counter_ns()
                request = parts[0]
                if len(parts) == 1 and request == MODEL + COMPACT:
                    sock.send(COMPACT)
                    continue
                data = decode(request) if len(parts) == 1 else None
                if data is None:
                    sock.send(b"")
                    continue
                # On a runtime error launchd reloads the model. Frigate falls
                # back locally if a response is missing, late or invalid.
                if metrics is None:
                    sock.send(infer(session, data))
                else:
                    timing = []
                    ready = time.perf_counter_ns()
                    reply = infer(session, data, timing)
                    done = time.perf_counter_ns()
                    sock.send(reply)
                    metrics.emit(
                        start, ready - start, timing[0] - ready, done - timing[0]
                    )
    finally:
        auth.stop()


if __name__ == "__main__":
    os.umask(0o077)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("host_keys", type=Path)
    parser.add_argument("--port", type=int, default=5556)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, metavar="CLIENT_KEYS")
    action.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.host_keys, args.prepare)
    else:
        serve(args.host_keys, load_model(args.model), args.port)
