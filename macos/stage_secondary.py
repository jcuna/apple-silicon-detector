"""Stage one optional independent YOLO worker without touching running agents."""

import argparse
import os
import plistlib
import shutil
import sys
import tempfile
from pathlib import Path

from stage_workers import SOURCE, agent, digest

LABEL = "com.smarthome.detector-secondary"


def stage(release, primary, library):
    if release.exists():
        raise FileExistsError("Choose a new release directory")
    # Use the installed model snapshot, never the mutable download directory.
    spec = plistlib.loads((primary / "com.smarthome.detector.plist").read_bytes())
    if (
        spec["Label"] != "com.smarthome.detector"
        or Path(spec["WorkingDirectory"]).resolve() != primary.resolve()
    ):
        raise ValueError("Expected the primary YOLO release")
    if Path(spec["ProgramArguments"][0]) != Path(sys.executable):
        raise ValueError("Use the same Python runtime as the primary detector")
    env = spec["EnvironmentVariables"]
    if env.get("FRIGATE_NATIVE_YOLO") == "1":
        raise ValueError("Requires the ONNX Runtime primary worker")
    release.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=release.parent) as tmp:
        root = Path(tmp) / "worker"
        (root / "detector").mkdir(parents=True)
        (root / "models").mkdir()
        for name in (
            "detector_service.py",
            "zmq_onnx_client.py",
            "model_util.py",
            "worker_metrics.py",
        ):
            source = SOURCE / "detector" / name
            if digest(source) != digest(primary / "detector" / name):
                raise ValueError(f"Primary worker differs from this checkout: {name}")
            shutil.copyfile(source, root / "detector" / name)
        model = primary / "models/yolo.onnx"
        copy = root / "models/yolo.onnx"
        shutil.copyfile(model, copy)
        if digest(copy) != digest(model):
            raise ValueError("Model changed while staging")
        for testing in (True, False):
            job = agent(release, library, None, "detector", testing)
            job["Label"] = LABEL + (".test" if testing else "")
            job["ProgramArguments"][-1] = "15557" if testing else "5557"
            log = (
                release / "detector-secondary.test.log"
                if testing
                else library / "Logs/FrigateDetector/DetectorSecondary.log"
            )
            job["StandardErrorPath"] = job["StandardOutPath"] = str(log)
            if socket := env.get("DETECTOR_METRICS_SOCKET"):
                job["EnvironmentVariables"]["DETECTOR_METRICS_SOCKET"] = socket + (
                    ".test" if testing else ""
                )
            (root / (job["Label"] + ".plist")).write_bytes(plistlib.dumps(job))
        root.rename(release)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--primary", type=Path, required=True)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("Run with the worker virtual environment's Python")
    stage(args.release.resolve(), args.primary.resolve(), Path.home() / "Library")
