"""Stage an independent release. Never load agents or change existing credentials."""

import argparse
import hashlib
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def agent(release, library, keys, name, testing):
    face = name == "arcface"
    port = (5556 if face else 5555) + (10000 if testing else 0)
    label = f"com.smarthome.{name}" + (".test" if testing else "")
    if face:
        args = [
            release / "detector/arcface_server.py",
            keys,
            "--model",
            release / "models/arcface.onnx",
            "--port",
            port,
        ]
    else:
        args = [release / "detector/detector_service.py", port]
    log = (
        release / f"{name}.test.log"
        if testing
        else library
        / "Logs/FrigateDetector"
        / ("ArcFace.log" if face else "DetectorAgent.log")
    )
    return {
        "Label": label,
        "ProgramArguments": [sys.executable, "-B", "-u", *map(str, args)],
        "WorkingDirectory": str(release),
        "EnvironmentVariables": {"ORT_DISABLE_TELEMETRY": "1"},
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30 if face else 10,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }


def stage(release, cache, keys, library, *, native_yolo=False, metrics_socket=None):
    if release.exists():
        raise FileExistsError("Choose a new release directory")
    for path in (
        keys / "server.key_secret",
        keys / "allowed/client.key",
        cache / "arcface-client/client.key_secret",
        cache / "arcface-client/server.key",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    release.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    (library / "Logs/FrigateDetector").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=release.parent) as tmp:
        root = Path(tmp) / "worker"
        (root / "detector").mkdir(parents=True)
        (root / "models").mkdir()
        for path in (SOURCE / "detector").glob("*.py"):
            shutil.copyfile(path, root / "detector" / path.name)
        for model in (cache / "yolo.onnx", cache / "facedet/arcface.onnx"):
            copy = root / "models" / model.name
            shutil.copyfile(model, copy)
            if digest(copy) != digest(model):
                raise ValueError("Model changed while staging")
        if native_yolo:
            (root / "models/yolo.sha256").write_text(digest(root / "models/yolo.onnx"))
            subprocess.run(
                [
                    "xcrun",
                    "clang",
                    "-O3",
                    "-fobjc-arc",
                    "-Wall",
                    "-Werror",
                    "-dynamiclib",
                    "-framework",
                    "CoreML",
                    "-framework",
                    "Foundation",
                    str(SOURCE / "detector/native_yolo.m"),
                    "-o",
                    str(root / "detector/native_yolo.dylib"),
                ],
                check=True,
            )
        for testing in (True, False):
            for name in ("detector", "arcface"):
                spec = agent(release, library, keys, name, testing)
                if metrics_socket:
                    spec["EnvironmentVariables"]["DETECTOR_METRICS_SOCKET"] = str(
                        metrics_socket
                    ) + (".test" if testing else "")
                if native_yolo and name == "detector":
                    spec["EnvironmentVariables"]["FRIGATE_NATIVE_YOLO"] = "1"
                with (root / (spec["Label"] + ".plist")).open("xb") as stream:
                    plistlib.dump(spec, stream)
        root.rename(release)


if __name__ == "__main__":
    os.umask(0o077)
    library = Path.home() / "Library"
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("--model-cache", required=True, type=Path)
    parser.add_argument(
        "--keys",
        type=Path,
        default=library / "Application Support/SmarthomeArcFace/keys",
    )
    parser.add_argument(
        "--native-yolo",
        action="store_true",
        help="Build and enable direct CoreML for compatible YOLO releases",
    )
    parser.add_argument(
        "--metrics-socket",
        type=Path,
        help="Send anonymous timings to a local dashboard Unix socket (test jobs append .test)",
    )
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("Run with the worker virtual environment's Python")
    stage(
        args.release.resolve(),
        args.model_cache.resolve(),
        args.keys.resolve(),
        library,
        native_yolo=args.native_yolo,
        metrics_socket=args.metrics_socket.resolve() if args.metrics_socket else None,
    )
