"""Independent Detector Console service. Run one process per state directory."""

import asyncio
import logging
import os
import secrets
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path

import host
import uvicorn
from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.staticfiles import StaticFiles
from metrics import WINDOWS, Collector, Store
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
STATE = Path(
    os.getenv(
        "CONSOLE_STATE", Path.home() / "Library/Application Support/DetectorConsole"
    )
)
PORT = int(os.getenv("CONSOLE_PORT", "8787"))
BIND = os.getenv("CONSOLE_BIND", "127.0.0.1")
LAN = BIND != "127.0.0.1"
AUTH = "console_session"
SCHEME = "https" if LAN else "http"
HOSTS = [f"{BIND}:{PORT}"] + ([] if LAN else [f"localhost:{PORT}"])


class Preferences(BaseModel):
    retention: int = Field(7, ge=1, le=30)
    interval: int = Field(5, ge=2, le=30)
    monitor_frigate: bool = True


class Login(BaseModel):
    token: str = Field(min_length=1, max_length=128)


class Console:
    def __init__(self):
        self.collector = Collector()
        self.snapshot = {}
        self.sessions = {}
        self.failures = []
        self.settings = Preferences()
        self.frigate = {"status": "checking"}
        self.previous = {}
        self.cache = {}
        self.history_lock = asyncio.Lock()
        self.action = asyncio.Lock()
        self.last_saved = time.monotonic()
        self.waiters = set()
        self.dropped = False

    def authorized(self, req):
        return self.sessions.get(req.cookies.get(AUTH), 0) > time.monotonic()

    async def poll(self):
        while True:
            previous = time.monotonic()
            try:
                state, workers, lines = await asyncio.to_thread(
                    lambda: (
                        host.system(),
                        host.workers(),
                        host.logs(),
                    )
                )
                ts = int(time.time())
                changes = []
                batch = self.collector.take()
                span = max(0.1, time.monotonic() - self.last_saved)
                self.last_saved = time.monotonic()
                for name, d in workers.items():
                    prev = self.previous.get(name)
                    if prev and (d["pid"], d["online"]) != (
                        prev["pid"],
                        prev["online"],
                    ):
                        status = (
                            ("restarted" if prev["online"] else "recovered")
                            if d["online"]
                            else "unavailable"
                        )
                        changes.append((ts, name, status, d["pid"]))
                    if prev and "secondary" in d and "secondary" in prev:
                        other = d["secondary"]
                        if other["pid"] != prev["secondary"]["pid"]:
                            changes.append(
                                (ts, name, "secondary PID changed", other["pid"])
                            )
                    batch[name].update(cpu=d["cpu"], mem=d["mem"])
                    d["rate"] = round(batch[name]["n"] / span, 2)
                    d["last"] = self.collector.last.get(name)
                self.previous = workers
                try:
                    await asyncio.to_thread(
                        self.db.save, ts, span, batch, changes, self.settings.retention
                    )
                    self.dropped = False
                except Exception:
                    self.dropped = True
                    logging.exception("Cannot persist metrics")
                self.cache.pop("live", None)
                self.cache.pop("1h", None)
                self.snapshot = dict(
                    at=ts,
                    system=state,
                    workers=workers,
                    frigate=self.frigate,
                    chip=self.chip,
                    hostname=socket.gethostname(),
                    settings=self.settings.model_dump(),
                    storage_error=self.dropped,
                    logs=lines,
                    lan=LAN,
                )
                for event in self.waiters:
                    event.set()
            except Exception:
                logging.exception("Sampling failed")
            await asyncio.sleep(
                max(1, self.settings.interval - (time.monotonic() - previous))
            )

    async def poll_frigate(self):
        while True:
            try:
                snapshot = (
                    await asyncio.to_thread(host.frigate)
                    if self.settings.monitor_frigate
                    else {"status": "disabled"}
                )
                rates = snapshot.pop("camera_rates", {})
                self.frigate = snapshot
                if rates and snapshot.get("sample_time"):
                    try:
                        await asyncio.to_thread(
                            self.db.save_cameras,
                            snapshot,
                            rates,
                            self.settings.retention,
                        )
                    except Exception:
                        logging.exception("Cannot persist Frigate camera rates")
                        self.frigate["storage_error"] = True
            except Exception:
                self.frigate = {"status": "offline"}
            await asyncio.sleep(30)


service = Console()


@asynccontextmanager
async def lifespan(app):
    os.umask(0o077)
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    STATE.chmod(0o700)
    token = STATE / "admin.token"
    if not token.exists():
        with token.open("x") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    service.token = token.read_text().strip()
    if len(service.token) < 32:
        raise ValueError("Invalid admin token")
    prefs = STATE / "settings.json"
    if prefs.exists():
        service.settings = Preferences.model_validate_json(prefs.read_text())
    service.db = Store(STATE / "metrics.sqlite")
    service.chip = host.command(
        "/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"
    ).strip()
    path = STATE / ("events.sock.test" if host.TEST else "events.sock")
    if path.is_socket():
        path.unlink()
    transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
        lambda: service.collector, local_addr=str(path), family=socket.AF_UNIX
    )
    tasks = [asyncio.create_task(fn()) for fn in (service.poll, service.poll_frigate)]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        transport.close()
        path.unlink(missing_ok=True)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def protect(req: Request, call_next):
    host_header = req.headers.get("host")
    if host_header not in HOSTS:
        return Response(status_code=400)
    if (
        req.method not in ("GET", "HEAD")
        and req.headers.get("origin") != f"{SCHEME}://{host_header}"
    ):
        return Response(status_code=403)
    if req.headers.get("sec-fetch-site") == "cross-site" and req.url.path.startswith(
        "/api/"
    ):
        return Response(status_code=403)
    if req.url.path.startswith("/api/") and req.url.path != "/api/login":
        if (LAN or req.method != "GET") and not service.authorized(req):
            return Response(status_code=401)
    res = await call_next(req)
    res.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; style-src 'self' 'unsafe-inline'; connect-src 'self' "
            + ("wss://" if LAN else "ws://")
            + host_header,
        }
    )
    return res


@app.post("/api/login")
async def login(body: Login, response: Response):
    now = time.monotonic()
    service.failures = [t for t in service.failures if t > now - 60]
    if len(service.failures) >= 8:
        raise HTTPException(429, "Try again in a minute")
    if not secrets.compare_digest(body.token.strip().encode(), service.token.encode()):
        service.failures.append(now)
        raise HTTPException(401, "Invalid token")
    service.sessions = {s: t for s, t in service.sessions.items() if t > now}
    key = secrets.token_urlsafe(32)
    service.sessions[key] = now + 3600
    response.set_cookie(
        AUTH, key, max_age=3600, httponly=True, samesite="strict", secure=LAN
    )
    return {"ok": True}


@app.post("/api/logout")
async def logout(req: Request, response: Response):
    service.sessions.pop(req.cookies.get(AUTH), None)
    response.delete_cookie(AUTH)
    return {"ok": True}


@app.get("/api/status")
async def status(req: Request):
    return dict(**service.snapshot, admin=service.authorized(req))


@app.get("/api/history/{window}")
async def history(window: str):
    if window not in WINDOWS:
        raise HTTPException(404)
    async with service.history_lock:
        expires, result = service.cache.get(window, (0, None))
        if time.monotonic() >= expires:
            result = await asyncio.to_thread(
                service.db.history, window, int(time.time())
            )
            ttl = {"24h": 60, "7d": 300}.get(window, service.settings.interval)
            service.cache[window] = time.monotonic() + ttl, result
        return result


@app.post("/api/settings")
async def settings(body: Preferences):
    tmp = STATE / "settings.tmp"
    tmp.write_text(body.model_dump_json())
    tmp.replace(STATE / "settings.json")
    service.settings = body
    service.cache.clear()
    return {"ok": True}


@app.post("/api/{name}/{action}")
async def operate(name: str, action: str):
    if name not in host.JOBS or action not in ("restart", "benchmark"):
        raise HTTPException(404)
    if service.action.locked():
        raise HTTPException(409, "Another operation is in progress")
    async with service.action:
        try:
            return await asyncio.to_thread(getattr(host, action), name)
        except Exception:
            logging.warning("Failed %s for %s", action, name)
            raise HTTPException(
                503, "Operation failed. Check worker logs, model and client key setup."
            ) from None


@app.websocket("/api/live")
async def live(ws: WebSocket):
    if (
        ws.headers.get("host") not in HOSTS
        or ws.headers.get("origin") != f"{SCHEME}://{ws.headers.get('host')}"
    ):
        return await ws.close(code=1008)
    if LAN and not service.authorized(ws):
        return await ws.close(code=1008)
    await ws.accept()
    event = asyncio.Event()
    service.waiters.add(event)
    try:
        while True:
            if LAN and not service.authorized(ws):
                return await ws.close(code=1008)
            await ws.send_json(dict(**service.snapshot, admin=service.authorized(ws)))
            await asyncio.wait_for(event.wait(), timeout=50)
            event.clear()
    except (TimeoutError, OSError, RuntimeError, WebSocketDisconnect):
        pass
    finally:
        service.waiters.discard(event)


app.mount(
    "/", StaticFiles(directory=ROOT / "dist", html=True, check_dir=False), name="ui"
)

if __name__ == "__main__":
    tls = {}
    if LAN:
        tls = dict(
            ssl_certfile=os.environ["CONSOLE_CERT"],
            ssl_keyfile=os.environ["CONSOLE_KEY"],
        )
    uvicorn.run(app, host=BIND, port=PORT, access_log=False, proxy_headers=False, **tls)
