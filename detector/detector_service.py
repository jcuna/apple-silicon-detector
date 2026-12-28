"""Run the local Frigate receiver under launchd without an interactive shell."""

import logging
import os
import sys
from pathlib import Path

from zmq_onnx_client import ZmqOnnxClient


def main():
    model = Path(__file__).resolve().parents[1] / "models/yolo.onnx"
    # A reconnected Frigate may immediately send pixels without a handshake.
    client = ZmqOnnxClient(
        endpoint=f"tcp://127.0.0.1:{int(sys.argv[1])}", model_path=str(model)
    )
    if not client.model_ready or client.session is None:
        raise RuntimeError("Cannot start detector without the configured model")
    if "CoreMLExecutionProvider" not in client.session.get_providers():
        raise RuntimeError("CoreML unavailable")
    if os.getenv("FRIGATE_NATIVE_YOLO") == "1":
        try:
            from native_yolo import NativeYolo

            client.session = NativeYolo(client.session, model)
            logging.info("Direct CoreML YOLO active, startup outputs match")
        except Exception:
            logging.exception("Native YOLO unavailable, keeping ONNX Runtime")
    if os.getenv("DETECTOR_METRICS_SOCKET"):
        from worker_metrics import Reporter

        client.metrics = Reporter(1)
    client.start_server()


if __name__ == "__main__":
    main()
