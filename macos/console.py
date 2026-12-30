"""Install and manage the optional web console separately from inference."""

import argparse
import hashlib
import ipaddress
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "dashboard"
LABEL = "com.smarthome.detector-console"
LIBRARY = Path.home() / "Library"
STATE = LIBRARY / "Application Support/DetectorConsole"
PLIST = LIBRARY / "LaunchAgents" / (LABEL + ".plist")
DOMAIN = f"gui/{os.getuid()}"
JOB = f"{DOMAIN}/{LABEL}"


def loaded():
    return (
        subprocess.run(["launchctl", "print", JOB], capture_output=True).returncode == 0
    )


def start():
    if loaded():
        return
    for delay in (0, 0.5, 1, 2):
        time.sleep(delay)
        result = subprocess.run(
            ["launchctl", "bootstrap", DOMAIN, str(PLIST)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return
        if result.returncode != 5:
            break
    raise RuntimeError(result.stderr.strip())


def stop():
    if loaded():
        subprocess.run(["launchctl", "bootout", JOB], check=True)
        # bootout may return before the old label disappears. Otherwise
        # start() can mistake the exiting process for the replacement.
        for _ in range(100):
            if not loaded():
                return
            time.sleep(0.1)
        raise RuntimeError("Console job did not unload")


def set_plist(payload):
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=PLIST.parent, delete=False) as f:
        f.write(payload)
    os.replace(f.name, PLIST)


def install(args):
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "CONSOLE_BIND": args.bind,
        "CONSOLE_PORT": str(args.port),
        "CONSOLE_STATE": str(STATE),
    }
    lan = args.bind != "127.0.0.1"
    if lan:
        ip = ipaddress.IPv4Address(args.bind)
        if (
            not ip.is_private
            or ip.is_unspecified
            or ip.is_multicast
            or not (args.cert and args.key)
        ):
            raise ValueError(
                "Use a specific private IPv4 address, TLS certificate and private key"
            )
        env.update(
            CONSOLE_CERT=str(args.cert.resolve(strict=True)),
            CONSOLE_KEY=str(args.key.resolve(strict=True)),
        )
    if args.docker:
        env.update(
            CONSOLE_DOCKER=str(Path(shutil.which("docker") or "docker").absolute())
        )
        if not os.access(env["CONSOLE_DOCKER"], os.X_OK):
            raise ValueError("Install Docker Desktop or omit --docker")
        env["PATH"] = str(Path(env["CONSOLE_DOCKER"]).parent) + ":" + env["PATH"]
    if args.frigate_url:
        env.update(CONSOLE_FRIGATE=args.frigate_url)
    if args.client_keys:
        env.update(CONSOLE_ARCFACE_KEYS=str(args.client_keys.resolve(strict=True)))
    if not args.skip_build:
        for cmd in (["npm", "ci", "--no-fund", "--no-audit"], ["npm", "run", "build"]):
            subprocess.run(cmd, cwd=SOURCE / "ui", check=True)
    if not (SOURCE / "dist/index.html").is_file():
        raise RuntimeError("Missing production UI build")
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    STATE.chmod(0o700)
    req = SOURCE / "requirements.txt"
    runtime = STATE / "runtimes" / hashlib.sha256(req.read_bytes()).hexdigest()[:12]
    py = runtime / "bin/python"
    if not (runtime / ".ready").exists():
        venv.create(runtime, with_pip=True)
        subprocess.run(
            [str(py), "-m", "pip", "install", "--only-binary=:all:", "-r", str(req)],
            check=True,
        )
        subprocess.run([str(py), "-m", "pip", "check"], check=True)
        (runtime / ".ready").touch()
    release = STATE / "releases" / time.strftime("%Y%m%d-%H%M%S")
    release.mkdir(parents=True)
    for filename in ("server.py", "metrics.py", "host.py"):
        shutil.copyfile(SOURCE / filename, release / filename)
    shutil.copytree(SOURCE / "dist", release / "dist")
    log = LIBRARY / "Logs/FrigateDetector/Console.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    spec = {
        "Label": LABEL,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 10,
        "ProgramArguments": [str(py), "-B", str(release / "server.py")],
        "WorkingDirectory": str(release),
        "EnvironmentVariables": env,
        "StandardErrorPath": str(log),
        "StandardOutPath": str(log),
    }
    previous = PLIST.read_bytes() if PLIST.exists() else None
    running = loaded()
    url = ("https" if lan else "http") + f"://{args.bind}:{args.port}"
    if previous:
        (release / "previous.plist").write_bytes(previous)
    try:
        stop()
        set_plist(plistlib.dumps(spec))
        start()
        for _ in range(20):
            time.sleep(0.5)
            try:
                pid = service_pid()
                if (
                    not pid
                    or subprocess.run(
                        [
                            "/usr/sbin/lsof",
                            "-nP",
                            "-a",
                            "-p",
                            pid,
                            "-iTCP:" + str(args.port),
                            "-sTCP:LISTEN",
                        ],
                        capture_output=True,
                    ).returncode
                ):
                    continue
                if lan:
                    # Avoid bypassing certificate validation on a private network.
                    break
                with urllib.request.urlopen(url + "/api/status", timeout=2) as r:
                    if json.load(r).get("at"):
                        break
            except (OSError, ValueError):
                continue
        else:
            raise RuntimeError(f"Console failed to start. See {log}")
    except BaseException:
        stop()
        if previous:
            set_plist(previous)
            if running:
                start()
        else:
            PLIST.unlink(missing_ok=True)
        raise
    print(f"Detector Console at {url}\nAdmin token file {STATE / 'admin.token'}")


def service_pid():
    result = subprocess.run(["launchctl", "print", JOB], capture_output=True, text=True)
    return next(
        (
            s.split()[-1]
            for s in result.stdout.splitlines()
            if s.strip().startswith("pid = ")
        ),
        None,
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("install")
    setup.add_argument(
        "--skip-build", action="store_true", help="Use existing dashboard/dist"
    )
    setup.add_argument("--port", type=int, default=8787)
    setup.add_argument("--bind", default="127.0.0.1")
    setup.add_argument("--cert", type=Path)
    setup.add_argument("--key", type=Path)
    source = setup.add_mutually_exclusive_group()
    source.add_argument(
        "--docker",
        action="store_true",
        help="Read /api/stats inside the local frigate container",
    )
    source.add_argument("--frigate-url", help="Trusted Frigate base URL")
    setup.add_argument(
        "--client-keys", type=Path, help="ArcFace client directory for synthetic tests"
    )
    for action in ("start", "stop", "status", "uninstall"):
        commands.add_parser(action)
    args = parser.parse_args()
    if args.command == "install":
        if sys.version_info[:2] != (3, 11) or not 1024 <= args.port <= 65535:
            parser.error("Use Python 3.11 and port 1024–65535")
        install(args)
    elif args.command == "start":
        start()
    elif args.command == "stop":
        stop()
    elif args.command == "status":
        print("Console PID", service_pid() or "not running")
    else:
        stop()
        PLIST.unlink(missing_ok=True)
        print("Removed the console LaunchAgent. Preserved data in", STATE)


if __name__ == "__main__":
    main()
