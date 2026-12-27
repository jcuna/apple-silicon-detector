"""Activate a tested release or restore a saved pair of LaunchAgents."""

import argparse
import os
import plistlib
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

AGENTS = Path.home() / "Library/LaunchAgents"
DOMAIN = f"gui/{os.getuid()}"
JOBS = {"com.smarthome.detector": 5555, "com.smarthome.arcface": 5556}


def validate(source):
    for label in JOBS:
        path = source / (label + ".plist")
        with path.open("rb") as stream:
            spec = plistlib.load(stream)
        if spec["Label"] != label or not spec["KeepAlive"]:
            raise ValueError(f"Unexpected job in {path}")
        args = spec["ProgramArguments"]
        if not os.access(args[0], os.X_OK) or not Path(args[3]).is_file():
            raise ValueError(f"Missing runtime or script for {label}")


def bootstrap(target):
    # bootout can return before launchd has released the old service label.
    # Retry only a transient I/O error, including during rollback.
    command = ["launchctl", "bootstrap", DOMAIN, str(target)]
    for delay in (0, 0.25, 0.5, 1, 2, 3):
        if delay:
            time.sleep(delay)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0:
            return
        if result.returncode != 5:
            break
    raise RuntimeError(f"Cannot load {target.name}: {result.stderr.strip()}")


def switch(source, label):
    target = AGENTS / (label + ".plist")
    job = f"{DOMAIN}/{label}"
    with tempfile.NamedTemporaryFile(dir=AGENTS, delete=False) as temp:
        staging = Path(temp.name)
        try:
            temp.write((source / target.name).read_bytes())
            temp.flush()
            loaded = subprocess.run(["launchctl", "print", job], capture_output=True)
            if loaded.returncode == 0:
                subprocess.run(["launchctl", "bootout", job], check=True)
            os.replace(staging, target)
        finally:
            staging.unlink(missing_ok=True)
    bootstrap(target)
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        status = subprocess.run(
            ["launchctl", "print", job], capture_output=True, text=True
        )
        for line in status.stdout.splitlines():
            if line.strip().startswith("pid = "):
                pid = line.split()[-1]
                listening = subprocess.run(
                    [
                        "/usr/sbin/lsof",
                        "-nP",
                        "-a",
                        "-p",
                        pid,
                        f"-iTCP:{JOBS[label]}",
                        "-sTCP:LISTEN",
                    ],
                    capture_output=True,
                    text=True,
                )
                if f"127.0.0.1:{JOBS[label]} (LISTEN)" in listening.stdout:
                    print(f"{label} ready, PID {pid}", flush=True)
                    return
                break
        time.sleep(0.5)
    raise TimeoutError(f"{label} failed to listen")


def activate(source, backup):
    validate(source)
    validate(AGENTS)
    backup.mkdir(mode=0o700, parents=True, exist_ok=False)
    for label in JOBS:
        shutil.copyfile(AGENTS / (label + ".plist"), backup / (label + ".plist"))
    changed = []
    try:
        for label in JOBS:
            changed.append(label)
            switch(source, label)
    except BaseException:
        for label in reversed(changed):
            try:
                switch(backup, label)
            except Exception as err:
                print(f"Restore {label} manually from {backup}: {err}")
        raise


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--backup", type=Path, required=True)
    args = parser.parse_args()
    activate(args.source.resolve(), args.backup.resolve())
