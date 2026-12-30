"""Collect numeric observations only. All socket work runs on the asyncio loop."""

import asyncio
import json
import math
import os
import sqlite3
import struct
import time
from collections import Counter, defaultdict, deque
from contextlib import closing

PACKET = struct.Struct("!BQQQQ")
NAMES = {1: "yolo", 2: "arcface"}
WINDOWS = {"live": 300, "1h": 3600, "24h": 86400, "7d": 604800}


def summary(batch):
    """Each item contains the three durations in ms and an overlap flag."""
    latencies = [sum(item[:3]) for item in batch]
    return {
        "n": len(batch),
        "stages": [round(sum(row[i] for row in batch), 4) for i in range(3)],
        "overlap": sum(row[3] for row in batch),
        "busy_ms": round(sum(v for v, row in zip(latencies, batch) if row[3]), 4),
        "bins": Counter(round(v * 10) for v in latencies),
    }


class Collector(asyncio.DatagramProtocol):
    def __init__(self):
        self.recent = deque()
        self.pending = defaultdict(list)
        self.last = {}
        self.drop = 0

    def datagram_received(self, data, addr):
        if len(data) != PACKET.size:
            return
        kind, start, pre, model, post = PACKET.unpack(data)
        end = start + pre + model + post
        now = time.perf_counter_ns()
        if (
            kind not in NAMES
            or not 0 < model <= end - start < 5_000_000_000
            or not now - 6_000_000_000 < start < end <= now
        ):
            return
        if len(self.recent) > 4096 or len(self.pending[kind]) >= 4096:
            self.drop += 1
            return
        # Compare the inference intervals on the same host clock. Delay
        # aggregation so the slower member of an overlapping pair can arrive.
        row = [pre / 1e6, model / 1e6, post / 1e6, False]
        a, b = start + pre, start + pre + model
        for other, x, y, item, _ in reversed(self.recent):
            if other != kind and a < y and b > x:
                item[3] = row[3] = True
        self.recent.append((kind, a, b, row, now))
        self.last[NAMES[kind]] = {"at": time.time(), "ms": round(sum(row[:3]), 2)}
        self.drain(now)

    def drain(self, now):
        while self.recent and self.recent[0][-1] < now - 1_000_000_000:
            kind, _, _, row, _ = self.recent.popleft()
            self.pending[kind].append(row)

    def take(self, final=False):
        self.drain(time.perf_counter_ns() + (2_000_000_000 if final else 0))
        out = {name: summary(self.pending[k]) for k, name in NAMES.items()}
        self.pending.clear()
        return out


def percentile(hist, fraction):
    target = math.ceil(sum(hist.values()) * fraction)
    for value in sorted(hist):
        target -= hist[value]
        if target <= 0:
            return value / 10
    return None


class Store:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS samples (
                    ts INTEGER PRIMARY KEY, span REAL, data TEXT);
                CREATE TABLE IF NOT EXISTS camera_samples (
                    ts INTEGER PRIMARY KEY, detectors INTEGER, rates TEXT);
                CREATE TABLE IF NOT EXISTS events (
                    ts INTEGER, worker TEXT, status TEXT, pid INTEGER);
                CREATE INDEX IF NOT EXISTS by_event ON events(ts);
                """)
        os.chmod(path, 0o600)

    def save_cameras(self, snapshot, rates, days):
        # Keep camera names local. Multiple polls can see the same stats sample.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO camera_samples VALUES(?,?,?)",
                (
                    int(snapshot["sample_time"]),
                    snapshot["detector_count"],
                    json.dumps(rates),
                ),
            )
            db.execute(
                "DELETE FROM camera_samples WHERE ts < ?",
                (int(time.time()) - 86400 * days,),
            )

    def save(self, ts, span, data, events, days):
        cutoff = ts - 86400 * days
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO samples VALUES(?,?,?)",
                (ts, span, json.dumps(data, separators=(",", ":"))),
            )
            db.executemany("INSERT INTO events VALUES(?,?,?,?)", events)
            db.execute("DELETE FROM samples WHERE ts < ?", (cutoff,))
            db.execute("DELETE FROM camera_samples WHERE ts < ?", (cutoff,))
            db.execute("DELETE FROM events WHERE ts < ?", (cutoff,))

    def history(self, window, now):
        duration = WINDOWS[window]
        step = max(5, duration // 120)
        bins = {name: Counter() for name in NAMES.values()}
        totals = {name: Counter() for name in NAMES.values()}
        points = defaultdict(lambda: defaultdict(Counter))
        elapsed = 0
        with closing(sqlite3.connect(self.path)) as db:
            for ts, span, data in db.execute(
                "SELECT * FROM samples WHERE ts>? ORDER BY ts", (now - duration,)
            ):
                elapsed += span
                for name, d in json.loads(data).items():
                    bins[name].update({int(k): v for k, v in d["bins"].items()})
                    row = points[ts // step * step][name]
                    row.update(
                        n=d["n"],
                        total=sum(d["stages"]),
                        cpu=d["cpu"],
                        mem=d["mem"],
                        samples=1,
                        span=span,
                    )
                    totals[name].update(
                        n=d["n"],
                        overlap=d["overlap"],
                        busy=d["busy_ms"],
                        pre=d["stages"][0],
                        model=d["stages"][1],
                        post=d["stages"][2],
                    )
            events = [
                dict(at=t, worker=w, status=s, pid=p)
                for t, w, s, p in db.execute(
                    "SELECT * FROM events WHERE ts>? ORDER BY ts DESC LIMIT 100",
                    (now - duration,),
                )
            ]
        series = []
        for ts, rows in points.items():
            item = {"at": ts}
            for name, row in rows.items():
                item[name] = {
                    "ms": round(row["total"] / row["n"], 2) if row["n"] else None,
                    "rate": round(row["n"] / row["span"], 2),
                    "cpu": round(row["cpu"] / row["samples"], 1),
                    "mem": round(row["mem"] / row["samples"], 1),
                }
            series.append(item)
        stats = {}
        for name, agg in totals.items():
            n, b = agg["n"], agg["overlap"]
            ms = sum(agg[k] for k in ("pre", "model", "post"))
            stats[name] = {
                "n": n,
                "overlap": b,
                "busy": round(agg["busy"] / b, 2) if b else None,
                "solo": round((ms - agg["busy"]) / (n - b), 2) if n > b else None,
                "p50": percentile(bins[name], 0.5),
                "p95": percentile(bins[name], 0.95),
                "p99": percentile(bins[name], 0.99),
                "stages": [
                    round(agg[k] / n, 3) if n else None
                    for k in ("pre", "model", "post")
                ],
            }
        return {
            "series": series,
            "stats": stats,
            "events": events,
            "seconds": round(elapsed, 1),
            "step": step,
            "window": window,
        }
