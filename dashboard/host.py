"""Read fixed worker metadata. No arbitrary commands or file paths from HTTP."""

import functools
import hashlib
import json
import os
import plistlib
import re
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

import psutil
import zmq
from zmq.auth import load_certificate

HOME = Path.home()
JOBS = {
    "yolo": ("detector", 5555, "DetectorAgent.log", "yolo.onnx"),
    "arcface": ("arcface", 5556, "ArcFace.log", "arcface.onnx"),
}
SECONDARY = ("detector-secondary", 5557, "DetectorSecondary.log", "yolo.onnx")


def has_secondary():
    root = Path(os.environ["CONSOLE_TEST_ROOT"]) if TEST else AGENTS
    return (root / (job("secondary")[0] + ".plist")).is_file()


DOMAIN = f"gui/{os.getuid()}"
TEST = os.getenv("CONSOLE_TEST") == "1"
LOGS = HOME / "Library/Logs/FrigateDetector"
AGENTS = HOME / "Library/LaunchAgents"
CLIENT = os.getenv("CONSOLE_ARCFACE_KEYS")
FRIGATE = os.getenv("CONSOLE_FRIGATE", "")
DOCKER = os.getenv("CONSOLE_DOCKER", "")
PROCS = {}


def command(*args, timeout=3):
    return subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, check=True
    ).stdout


def job(name):
    label, port, log, model = SECONDARY if name == "secondary" else JOBS[name]
    return (
        f"com.smarthome.{label}" + (".test" if TEST else ""),
        port + (10000 if TEST else 0),
        log,
        model,
    )


@functools.lru_cache(maxsize=8)
def fingerprint(path, mtime):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_info(name):
    label, _, _, filename = job(name)
    p = Path(os.environ["CONSOLE_TEST_ROOT"]) if TEST else AGENTS
    try:
        spec = plistlib.loads((p / f"{label}.plist").read_bytes())
        root = Path(spec["WorkingDirectory"])
        model = root / "models" / filename
        return dict(
            release=root.name,
            sha=fingerprint(model, model.stat().st_mtime_ns),
            telemetry=bool(spec["EnvironmentVariables"].get("DETECTOR_METRICS_SOCKET")),
            native=spec["EnvironmentVariables"].get("FRIGATE_NATIVE_YOLO") == "1",
        )
    except (OSError, ValueError, KeyError, plistlib.InvalidFileException):
        return {}


def worker(name):
    label, port, _, filename = job(name)
    d = dict(
        name=name,
        port=port,
        label=label,
        model=filename,
        online=False,
        pid=None,
        uptime=0,
        cpu=0,
        mem=0,
        runs=0,
        exit=None,
        **model_info(name),
    )
    try:
        status = command("/bin/launchctl", "print", f"{DOMAIN}/{label}")
        fields = dict(re.findall(r"^\t([a-z ]+) = ([^\n]+)", status, re.M))
        d.update(
            runs=int(fields.get("runs", 0)),
            exit=fields.get("last terminating signal") or fields.get("last exit code"),
        )
        if "pid" not in fields:
            return d
        pid = int(fields["pid"])
        if name not in PROCS or PROCS[name].pid != pid or not PROCS[name].is_running():
            PROCS[name] = psutil.Process(pid)
        proc = PROCS[name]
        d.update(
            pid=pid,
            uptime=max(0, int(time.time() - proc.create_time())),
            cpu=round(proc.cpu_percent(), 1),
            mem=round(proc.memory_info().rss / 1048576, 1),
        )
        try:
            d["online"] = any(
                c.status == "LISTEN"
                and c.laddr.ip == "127.0.0.1"
                and c.laddr.port == port
                for c in proc.net_connections(kind="tcp")
            )
        except psutil.AccessDenied:
            d["online"] = f"127.0.0.1:{port} (LISTEN)" in command(
                "/usr/sbin/lsof",
                "-nP",
                "-a",
                "-p",
                str(pid),
                f"-iTCP:{port}",
                "-sTCP:LISTEN",
            )
    except (psutil.Error, ValueError, subprocess.SubprocessError, OSError):
        pass
    return d


def workers():
    state = {key: worker(key) for key in JOBS}
    if has_secondary():
        primary = state["yolo"]
        other = worker("secondary")
        primary["secondary"] = other
        primary["primary_online"] = primary["online"]
        primary["online"] = primary["online"] and other["online"]
        for key in ("mem", "cpu"):
            primary[key] = round(primary[key] + other[key], 1)
    return state


def system():
    ram = psutil.virtual_memory()
    return dict(
        cpu=psutil.cpu_percent(),
        ram=ram.percent,
        used=round((ram.total - ram.available) / 1073741824, 1),
        total=round(ram.total / 1073741824),
        cores=psutil.cpu_count(),
        uptime=int(time.time() - psutil.boot_time()),
    )


def frigate():
    if not (FRIGATE or DOCKER):
        return {"status": "disabled"}
    try:
        if FRIGATE:
            with urllib.request.urlopen(
                FRIGATE.rstrip("/") + "/api/stats", timeout=3
            ) as response:
                stats = json.load(response)
        else:
            stats = json.loads(
                command(
                    DOCKER,
                    "exec",
                    "frigate",
                    "python3",
                    "-c",
                    "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:5000/api/stats',timeout=3).read().decode())",
                    timeout=6,
                )
            )
        detectors = [d["inference_speed"] for d in stats["detectors"].values()]
        return dict(
            status="online",
            version=stats["service"]["version"],
            fps=stats["detection_fps"],
            skipped=stats["skipped_fps"],
            ms=round(statistics.mean(detectors), 2),
            detector_count=len(detectors),
            processed=stats.get("process_fps"),
            incoming=stats.get("camera_fps"),
            sample_time=stats["service"].get("last_updated"),
            camera_rates={
                name: [
                    cam.get(k)
                    for k in (
                        "camera_fps",
                        "process_fps",
                        "skipped_fps",
                        "detection_fps",
                        "expected_fps",
                    )
                ]
                for name, cam in stats["cameras"].items()
            },
            face=stats.get("embeddings", {}).get("face_recognition_speed"),
            cameras=sum(c["camera_fps"] > 0 for c in stats["cameras"].values()),
            at=time.time(),
        )
    except Exception:
        return {"status": "offline"}


def restart(name):
    label = job(name)[0]
    old = worker(name)["pid"]
    command("/bin/launchctl", "kickstart", "-k", f"{DOMAIN}/{label}", timeout=42)
    for _ in range(22):
        time.sleep(1)
        state = worker(name)
        if state["online"] and state["pid"] != old:
            return {
                "message": f"Worker listening on port {state['port']} · PID {state['pid']}"
            }
    raise RuntimeError("Listener did not return")


def benchmark(name):
    state = worker(name)
    if not state["online"]:
        raise RuntimeError("Service unavailable")
    with zmq.Context.instance().socket(zmq.REQ) as sock:
        sock.linger = 0
        sock.sndtimeo = sock.rcvtimeo = 2000
        if name == "arcface":
            if not CLIENT or not state.get("sha"):
                raise ValueError("ArcFace client key directory or model missing")
            keys = Path(CLIENT)
            sock.curve_publickey, sock.curve_secretkey = load_certificate(
                str(keys / "client.key_secret")
            )
            sock.curve_serverkey = load_certificate(str(keys / "server.key"))[0]
            payload = [
                b"arcface-u8-v1"
                + bytes.fromhex(state["sha"])
                + bytes([127]) * (112 * 112 * 3)
            ]
        else:
            header = {
                "shape": [1, 3, 640, 640],
                "dtype": "uint8",
                "normalize_uint8": True,
                "model_type": "yologeneric",
                "timing_v1": True,
            }
            payload = [json.dumps(header).encode(), bytes(640 * 640 * 3)]
        sock.connect(f"tcp://127.0.0.1:{state['port']}")
        times = []
        reference = None
        for i in range(11):
            start = time.perf_counter()
            sock.send_multipart(payload)
            reply = sock.recv_multipart()
            elapsed = (time.perf_counter() - start) * 1000
            if name == "arcface":
                if len(reply) != 1 or len(reply[0]) != 2048:
                    raise RuntimeError("Invalid ArcFace reply")
            elif (
                len(reply) != 2
                or len(reply[1]) != 480
                or "timing_v1" not in json.loads(reply[0])
            ):
                raise RuntimeError("Invalid YOLO reply")
            if i:
                times.append(elapsed)
                if reference != reply[-1]:
                    raise RuntimeError("Inconsistent output")
            else:
                reference = reply[-1]
        return {
            "message": f"10 identical replies · median {statistics.median(times):.2f} ms · max {max(times):.2f} ms"
        }


def sanitize(line):
    line = re.sub(r"(?i)(?:[a-z]+://)\S+", "[endpoint]", line)
    line = re.sub(
        r"(?i)(?:authorization|bearer|password|token|secret|private.key|api.key)\b.*",
        "[redacted]",
        line,
    )
    line = re.sub(r"/Users/[^/]+", "~", line)
    return line[:500]


def logs():
    entries = []
    sources = dict(JOBS)
    if has_secondary():
        sources["secondary"] = SECONDARY
    for name, source in sources.items():
        path = (
            Path(os.environ["CONSOLE_TEST_ROOT"]) / f"{source[0]}.test.log"
            if TEST
            else LOGS / source[2]
        )
        try:
            with path.open("rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - 65536))
                lines = f.read(65536).decode(errors="replace").splitlines()
        except OSError:
            continue
        for line in lines[-250:]:
            match = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[,.]\d+ (.*)", line)
            if not match:
                continue
            ts, raw = match.groups()
            level = re.search(r"\b(INFO|ERROR|WARNING|DEBUG|CRITICAL)\b", raw)
            if not level:
                # Avoid forwarding arbitrary continuations and tracebacks.
                continue
            entries.append(
                dict(
                    at=ts,
                    worker="yolo" if name == "secondary" else name,
                    level=level.group(),
                    text=("[5557] " if name == "secondary" else "")
                    + sanitize(raw[level.end() :].lstrip(" -")),
                )
            )
    return sorted(entries, key=lambda e: e["at"], reverse=True)[:400]
