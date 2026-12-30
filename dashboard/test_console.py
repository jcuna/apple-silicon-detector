"""Run from dashboard/ with python -m unittest. No workers required."""

import asyncio
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import host
import server
from fastapi.testclient import TestClient
from metrics import PACKET, Collector, Store


class MetricsTests(unittest.TestCase):
    def test_overlap_counts_only_concurrent_inference(self):
        collector = Collector()
        now = time.perf_counter_ns() - 100_000_000
        collector.datagram_received(b"bad", None)
        collector.datagram_received(PACKET.pack(9, now, 0, 1, 0), None)
        collector.datagram_received(PACKET.pack(1, now, 0, 0, 0), None)
        collector.datagram_received(PACKET.pack(1, now, 0, 8_000_000, 0), None)
        collector.datagram_received(
            PACKET.pack(2, now + 6_000_000, 0, 5_000_000, 0), None
        )
        collector.datagram_received(
            PACKET.pack(1, now + 8_000_000, 3_000_000, 9_000_000, 0), None
        )
        data = collector.take(final=True)
        self.assertEqual(data["yolo"]["n"], 2)
        self.assertEqual(data["arcface"]["overlap"], 1)
        self.assertEqual(data["yolo"]["overlap"], 1)
        self.assertEqual(collector.take()["yolo"]["n"], 0)
        with tempfile.TemporaryDirectory() as root:
            store = Store(Path(root) / "db")
            for d in data.values():
                d.update(cpu=1, mem=2)
            store.save(90000, 5, data, [(90000, "yolo", "restarted", 10)], 1)
            h = store.history("live", 90001)
            self.assertEqual(h["stats"]["yolo"]["p50"], 8)
            self.assertEqual(h["stats"]["yolo"]["p95"], 12)
            self.assertEqual(h["stats"]["yolo"]["solo"], 12)
            self.assertEqual(h["stats"]["yolo"]["busy"], 8)
            self.assertEqual(h["series"][0]["yolo"]["rate"], 0.4)
            self.assertEqual(len(h["events"]), 1)
            idle = collector.take()
            for d in idle.values():
                d.update(cpu=0, mem=0)
            store.save(180000, 5, idle, [], 1)
            h = store.history("7d", 180001)
            self.assertEqual(h["events"], [])
            self.assertIsNone(h["stats"]["yolo"]["p99"])
            self.assertEqual(len(h["series"]), 1)

    def test_log_redaction(self):
        line = host.sanitize("rtsp://admin:abc@camera /Users/private/folder token=abc")
        self.assertNotIn("abc", line)
        self.assertNotIn("private", line)


class ApiTests(unittest.TestCase):
    def setUp(self):
        old = os.umask(0o077)
        self.addCleanup(os.umask, old)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = root
        instance = server.Console()

        async def idle():
            await asyncio.Event().wait()

        instance.poll = instance.poll_frigate = idle
        self.enterContext(
            patch.multiple(
                server,
                STATE=root,
                service=instance,
                LAN=False,
                SCHEME="http",
                HOSTS=["127.0.0.1:8787"],
            )
        )
        self.enterContext(patch.object(host, "command", return_value="test"))
        self.restart = self.enterContext(
            patch.object(host, "restart", return_value={"message": "ok"})
        )
        url = "http://127.0.0.1:8787"
        self.client = self.enterContext(
            TestClient(server.app, base_url=url, headers={"origin": url})
        )
        self.token = (root / "admin.token").read_text().strip()
        self.assertEqual((root / "admin.token").stat().st_mode & 0o777, 0o600)

    def test_permissions(self):
        client = self.client
        path = "/api/yolo/restart"
        self.assertEqual(client.get("/api/status").status_code, 200)
        self.assertEqual(
            client.get("/api/status", headers={"host": "bad"}).status_code, 400
        )
        self.assertEqual(client.post(path).status_code, 401)
        self.assertEqual(
            client.post("/api/login", json={"token": "bad"}).status_code, 401
        )
        self.assertEqual(
            client.post("/api/login", json={"token": self.token}).status_code, 200
        )
        self.assertEqual(
            client.post(path, headers={"origin": "http://other"}).status_code, 403
        )
        self.assertEqual(client.post("/api/other/restart").status_code, 404)
        self.restart.assert_not_called()
        self.assertEqual(client.post(path).status_code, 200)
        self.restart.assert_called_once_with("yolo")
        self.assertEqual(
            client.post("/api/settings", json={"retention": 31}).status_code, 422
        )
        self.assertEqual(
            client.post("/api/settings", json={"interval": 3}).status_code, 200
        )
        self.assertTrue((self.root / "settings.json").exists())
        client.post("/api/logout")
        self.assertEqual(client.post(path).status_code, 401)
        with patch.object(server, "LAN", True):
            self.assertEqual(client.get("/api/status").status_code, 401)
            self.assertEqual(client.get("/api/history/live").status_code, 401)

    def test_stream(self):
        with self.client.websocket_connect(
            "/api/live",
            headers={"host": "127.0.0.1:8787", "origin": "http://127.0.0.1:8787"},
        ) as ws:
            self.assertFalse(ws.receive_json()["admin"])
        self.assertEqual(self.client.get("/api/history/invalid").status_code, 404)
        self.assertEqual(self.client.get("/api/history/live").json()["series"], [])


class ParallelTests(unittest.TestCase):
    def test_secondary_offline_and_totals(self):
        def sample(name):
            return dict(online=name != "secondary", mem=4.5, cpu=2.3)

        with (
            patch.object(host, "worker", side_effect=sample),
            patch.object(host, "has_secondary", return_value=True),
        ):
            workers = host.workers()
        self.assertEqual(set(workers), {"yolo", "arcface"})
        self.assertFalse(workers["yolo"]["online"])
        self.assertTrue(workers["yolo"]["primary_online"])
        self.assertEqual(workers["yolo"]["mem"], 9)
        self.assertEqual(workers["yolo"]["cpu"], 4.6)
        self.assertEqual(workers["arcface"]["mem"], 4.5)

    def test_camera_retention(self):
        import sqlite3
        from contextlib import closing

        with tempfile.TemporaryDirectory() as root:
            store = Store(Path(root) / "db")
            now = int(time.time())
            for ts in (now - 90000, now, now):
                store.save_cameras(
                    dict(sample_time=ts, detector_count=2), {"gate": [5, 4, 1, 7, 5]}, 1
                )
            with closing(sqlite3.connect(store.path)) as db:
                self.assertEqual(
                    db.execute("SELECT ts, detectors FROM camera_samples").fetchall(),
                    [(now, 2)],
                )
            self.assertNotIn("gate", str(store.history("live", now)))
