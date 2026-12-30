import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "macos"))
from camera_report import summarize  # noqa: E402


class CameraReportTests(unittest.TestCase):
    def test_aggregate_requires_all_online(self):
        with tempfile.TemporaryDirectory() as root:
            db = Path(root) / "db"
            with closing(sqlite3.connect(db)) as con, con:
                con.execute(
                    "CREATE TABLE camera_samples(ts INTEGER, detectors INTEGER, rates TEXT)"
                )
                con.executemany(
                    "INSERT INTO camera_samples VALUES(?,?,?)",
                    [
                        (99, 1, '{"a":[1,1,0,2,1]}'),
                        (100, 2, '{"a":[5,4,1,6,5],"b":[5,5,0,3,5]}'),
                        (101, 2, '{"a":[5,5,0,4,5],"b":[0,0,0,0,5]}'),
                    ],
                )
            rows = list(summarize(db, 100))
            self.assertEqual(len(rows), 3)
            self.assertIn((2, None, 1, 10, 9, 10, 1, 10, 9), rows)
            self.assertIn((2, "a", 2, 5, 4.5, 5, 0.5, 10, 5), rows)
