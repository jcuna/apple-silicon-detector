"""Read retained camera rates locally, grouped by detector count and camera."""

import argparse
import json
import os
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean


def summarize(path, since):
    groups = defaultdict(list)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for count, encoded in db.execute(
            "SELECT detectors, rates FROM camera_samples WHERE ts>=? ORDER BY ts",
            (since,),
        ):
            rows = json.loads(encoded)
            active = []
            for camera, row in rows.items():
                if len(row) != 5 or any(v is None for v in row) or row[0] <= 0:
                    continue
                groups[count, camera].append(row)
                active.append(row)
            if active and len(active) == len(rows):
                groups[count, None].append([sum(col) for col in zip(*active)])
    for (count, camera), rows in groups.items():
        incoming, processed, skipped, requests, target = map(mean, zip(*rows))
        yield (
            count,
            camera,
            len(rows),
            incoming,
            processed,
            target,
            skipped,
            100 * skipped / incoming,
            requests,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=24)
    args = parser.parse_args()
    if not 0 < args.hours <= 720:
        parser.error("Choose a positive window up to 720 hours")
    default = Path.home() / "Library/Application Support/DetectorConsole"
    db = Path(os.getenv("CONSOLE_STATE", default)) / "metrics.sqlite"
    rows = list(summarize(db, time.time() - args.hours * 3600))
    if not rows:
        raise SystemExit("No online camera samples in this window")
    print(
        "Det Camera                    N   Input  Process  Target   Skip  Skip %  Regions/s"
    )
    for n, camera, count, incoming, proc, target, skip, pct, req in sorted(
        rows, key=lambda r: (r[0], r[1] is None, -r[6])
    ):
        print(
            f"{n:3} {camera or '[all online]':<21} {count:5} {incoming:7.2f} {proc:8.2f} {target:7.2f} {skip:6.2f} {pct:7.1f} {req:10.2f}"
        )
