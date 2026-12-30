# Detector Console

This optional macOS LaunchAgent monitors the [headless workers](../WORKERS.md).
It has its own environment, release directory and lifecycle. The standalone
FrigateDetector.app and the worker installation do not require the console.

## Install

Run from the repository root with Python 3.11 and Node 22.12+ (tested with
Node 24). The installer runs npm ci, builds the React UI, installs pinned
Python wheels in a dedicated virtual environment, stages the server and
static files, then loads the per-user LaunchAgent. No Node server runs at
login. Repeating install upgrades the console and preserves history. If
startup fails, the installer attempts to restore the previous LaunchAgent.

```sh
python3.11 macos/console.py install
python3.11 macos/console.py status
python3.11 macos/console.py stop
python3.11 macos/console.py start
```

Open [Detector Console](http://127.0.0.1:8787) on this Mac. Use
`--port 8788` if needed. Stop unloads the job until start or the next
login. Use `python3.11 macos/console.py uninstall` to remove the job and
prevent automatic startup. Both workers keep running. Data and runtime
directories remain on disk.

Optional install arguments

- `--docker` reads /api/stats inside the local container named frigate every
  30 seconds. Alternatively pass `--frigate-url http://127.0.0.1:5000` for a
  trusted local Frigate endpoint. Omit both to disable the integration.
  Avoid URLs with credentials. Arguments are saved in the LaunchAgent.
- `--client-keys /absolute/path/to/arcface-client` enables the ArcFace
  synthetic test using the existing CURVE client credentials. The server
  reads them only when the test runs. YOLO needs no client key.
- `--skip-build` reuses an existing dashboard/dist from npm run build.
- The default bind address is 127.0.0.1. For a trusted LAN only, specify a
  private IPv4 address via `--bind`, a trusted PEM certificate covering that
  address via `--cert` and its private key via `--key`. This requires HTTPS
  and login for all data, including the WebSocket. Do not expose this
  service to the internet.

## Access and privacy

Local users on the Mac can read status and recent worker logs. Review
this choice before installing on a shared machine. Select **Unlock controls**
and paste the contents of the private file below to change preferences,
restart a worker or run a benchmark. Each action targets a fixed service.
Restarts briefly interrupt that worker and require confirmation. Benchmarks
share compute with live detection and are included in timing history.

```text
~/Library/Application Support/DetectorConsole/admin.token
```

Protect the token like a password. Do not put it in a URL, logs or a repository.
Lock controls to end the current session. Sessions expire after one hour and
are cleared by a console restart. To rotate the token, stop the console,
move the old file to a secure location, then start the console again.
The console rejects unexpected hosts and cross-origin commands.

## Enable worker timings

Without telemetry the console can still monitor launchd jobs, listeners,
CPU, memory, logs and Frigate. To add timing data, append the following
option to the worker staging command in [WORKERS.md](../WORKERS.md), then
test and activate that release using the normal worker procedure.

```sh
--metrics-socket "$HOME/Library/Application Support/DetectorConsole/events.sock"
```

This sets DETECTOR_METRICS_SOCKET in the two new worker plists. Test jobs
append .test to the socket path. Keep the path short enough for a macOS
Unix socket. No change to Frigate is needed. To remove instrumentation,
stage the next worker release without this option.

Workers send a fixed-size nonblocking datagram after replying. It contains
a worker identifier, a monotonic start time and three stage durations.
Unavailable or full sockets drop samples and back off for two seconds.
No queue or disk I/O is added to inference. The server runs one FastAPI
process, pushes snapshots via WebSocket and persists aggregated numeric
samples and observed service transitions in SQLite. No camera images,
face vectors, detection results or worker log contents are saved in SQLite.

## Reading the dashboard

- **Overview** shows current status, host load and time-window medians.
  Throughput reflects recent timing messages. Idle windows have no latency.
- **Detectors** shows launchd state, configured runtime, model fingerprint,
  process and release. A listening port alone cannot establish model health.
- **Performance** shows per-stage means and approximate p50, p95 and p99
  using 0.1 ms buckets. These exclude network round trips. Overlap compares
  model execution intervals on the same host, with a one-second delay for
  late arrivals. Overlap can indicate contention but does not prove it.
  History covers five minutes, one hour, one day or seven days. Day and
  week views may be cached for one and five minutes respectively.
- **Logs** searches, pauses and exports a bounded tail of up to 400
  timestamped entries from DetectorAgent.log and ArcFace.log. Redaction
  is best effort. Check exports before sharing.
- **Diagnostics** shows listener checks, storage status, Frigate metrics
  and observed service transitions. Short transitions between polls may be
  missed. Synthetic tests warm up the worker then check ten replies for
  consistency. Use the replay tests for accuracy comparisons.
- **Settings** controls sampling (2–30 seconds), retention (1–30 days)
  and Frigate polling. Defaults are five seconds and seven days.
  Lower retention deletes older samples on the next write.

## Troubleshooting and development

The job label is com.smarthome.detector-console. See
`~/Library/Logs/FrigateDetector/Console.log` for startup errors and
`~/Library/Application Support/DetectorConsole` for releases, runtimes,
settings and metrics.sqlite. The server serves bundled fonts, charts and
static assets locally. Source changes require a rebuild and reinstall.

```sh
cd dashboard
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt httpx2==2.18.2
.venv/bin/python -m unittest
cd ui
npm ci
npm run build
```

The API tests use temporary state, mocked workers and a test client. For
an isolated preview use a separate CONSOLE_STATE directory, CONSOLE_PORT,
CONSOLE_TEST=1 and CONSOLE_TEST_ROOT pointing to a staged worker release.
Run server.py with the dashboard Python environment. This selects test
listeners on 15555 and 15556, their .test jobs, and events.sock.test.
Use the same test socket path when staging those jobs.

### Parallel inference monitoring

An installed secondary YOLO LaunchAgent adds its CPU and memory to the
YOLO card. Both receivers send the same timing event type, so throughput
counts completed requests across both, and latency is per request. Neither
the sum of stage durations nor its ratio to elapsed time is GPU utilization.
The details panel shows both listeners and compares model fingerprints.
Benchmark and restart target the primary. Secondary log lines carry a
port prefix. The diagnostic latency is the unweighted mean of Frigate's
detector estimates.

With Frigate monitoring configured and enabled, each 30-second poll saves
camera names and numeric input, processing, skip, region and expected rates
in the local SQLite camera_samples table under the same retention policy.
Camera-level rows stay out of the HTTP history response. From the fork root
on the Mac, inspect the last day or two with:

```sh
python3.11 macos/camera_report.py --hours 24
python3.11 macos/camera_report.py --hours 48
```

The report groups snapshots by detector count. Per-camera rows require
positive input, and the total requires all listed cameras online. Samples
are averages of rolling rates, not exact frame counts. Exclude maintenance,
restarts and benchmark traffic when interpreting changes. Skips refer to
the detection path, independent of recording and live video.
