"""Stream local event and current camera pixels only to check_native_yolo.py."""

import json
import sys

import cv2
import numpy as np
from compare_workers import fetch, objects


def main():
    if sys.stdout.isatty():
        raise SystemExit("Pipe the pixels to check_native_yolo.py")
    cv2.setLogLevel(0)
    for _, data in objects(limit=125):
        sys.stdout.buffer.write(data)
    stats = json.loads(fetch("stats"))
    for camera, details in stats["cameras"].items():
        if details["camera_fps"] > 0:
            encoded = np.frombuffer(fetch(camera + "/latest.jpg"), np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            pixels = cv2.resize(image, (640, 640))[:, :, ::-1].transpose(2, 0, 1)
            sys.stdout.buffer.write(pixels.tobytes())
    sys.stdout.buffer.write(bytes(640 * 640 * 3))


if __name__ == "__main__":
    main()
