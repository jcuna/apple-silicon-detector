# Maintaining the Apple Silicon workers

The optional [Detector Console](dashboard/README.md) runs separately from
both workers. To report per-request timings, include the console's
`--metrics-socket` option when staging a new worker release.

The fork carries the compact ZMQ receiver directly in the source tree. No
patching of an app bundle is necessary. The optional ArcFace service and
both LaunchAgents run independently of the interactive macOS app.

| Port on Mac loopback | Staging | Worker | Job |
| --- | --- | --- | --- |
| 5555 | 15555 | YOLO object detector | `com.smarthome.detector` |
| 5556 | 15556 | ArcFace embeddings | `com.smarthome.arcface` |

Both agents start at user login and restart on exit. The YOLO agent preloads
the configured weights before binding. Frigate can reconnect and send pixels
immediately after a crash. Compatible clients negotiate compact uint8 frames
and the receiver performs float32 normalization. Legacy float32 still works.
YOLO uses the upstream unauthenticated protocol. Keep it on loopback.

ArcFace uses ZMQ CURVE and a 32-byte model SHA-256 digest. The original
request carries the digest followed by one little-endian float32 NCHW
tensor of shape (1, 3, 112, 112) normalized to [-1, 1]. Both formats
return 512 float32 values. Invalid requests get an empty response.

A client can probe with the digest followed by ASCII `arcface-u8-v1`.
If the server returns that tag, the client may send the tag, digest and
37,632 NCHW pixel bytes in a single authenticated message. The server
converts to float32, divides by 127.5 and subtracts 1. Only use this
transport when this reproduces the original input exactly. Older workers
return an empty probe reply and keep using float32. Deploy the new worker
before the new client. No credential changes or precision changes are needed.

Face alignment, enrollment, scoring, decision
confirmation and CPU fallback belong to that client. No model weights,
credentials, images or embeddings belong in Git.

## Bring in upstream changes

Clone `git@github.com:jcuna/apple-silicon-detector.git` and keep `origin`
pointed at that fork. Use `upstream` only to fetch from
[frigate-nvr/apple-silicon-detector](https://github.com/frigate-nvr/apple-silicon-detector).
Use a clean working tree. Fetch and review the changes before merging.
If main has diverged, investigate before continuing.

```sh
# One-time setup for a fresh clone
git remote add upstream https://github.com/frigate-nvr/apple-silicon-detector.git
git remote set-url --push upstream DISABLED
git config remote.pushDefault origin

git fetch upstream --tags
git fetch origin
git switch main
git merge --ff-only origin/main
git log --oneline main..upstream/main
git merge --ff-only upstream/main
git push origin main
git switch develop
git merge --ff-only origin/develop
git merge main
```

Run the offline checks and stage the merge. Review model formats, dependency
pins, transport compatibility, numerical agreement, and median and tail
latency. After verification, publish develop and promote only the tested
commit. The default branch is `smarthome`. Keep `main` as a clean upstream mirror.

```sh
git push origin develop
git switch smarthome
git merge --ff-only origin/smarthome
git merge --ff-only develop
git push origin smarthome
git switch develop
```

Branch changes and pushes have no effect on running services. The runtime
loads a separate copy of the tested code and models.

## Stage a release

Run from the fork root on Apple Silicon using Python 3.11. Set `cache` to
the Frigate model cache containing `yolo.onnx`, `facedet/arcface.onnx` and
the existing `arcface-client` credentials. Use the same installed models
as Frigate. Changing a model requires a new release. Use a new environment
when the pins change. Retain the current one for rollback.

```sh
umask 077
base="$HOME/Library/Application Support/SmarthomeWorkers"
runtime="$base/runtimes/$(git rev-parse --short HEAD)/venv"
release="$base/releases/$(git rev-parse --short HEAD)"
cache="/absolute/path/to/frigate/model_cache"
keys="$HOME/Library/Application Support/SmarthomeArcFace/keys"
python3.11 -m venv "$runtime"
py="$runtime/bin/python3"
"$py" -m pip install --only-binary=:all: -r macos/requirements-workers.txt
"$py" -m pip check
"$py" -B -m unittest discover -s test -p 'test_*.py' -v
"$py" -B macos/stage_workers.py "$release" --model-cache "$cache" --keys "$keys"
```

For a first install only, generate the credentials before staging with
`"$py" -B detector/arcface_server.py "$keys" --prepare "$cache/arcface-client"`.
The command refuses to replace existing keys. The client directory must
be visible only to the intended Frigate instance. Never copy private keys
between hosts or replace existing credentials during a routine upgrade.

## Test without switching the live services

```sh
domain="gui/$(id -u)"
for name in detector arcface; do
  launchctl bootstrap "$domain" "$release/com.smarthome.$name.test.plist"
done
tail "$release/detector.test.log" "$release/arcface.test.log"
docker exec -i frigate python3 - < test/compare_workers.py
```

The comparison is optional for fresh installs without live reference
workers. It assumes a running Frigate container named `frigate`, the
640 × 640 YOLO input, compatible large ArcFace preprocessing, the internal
API, an existing face gallery and recent object events. It reads local
thumbnails and face crops into memory. It prints aggregate timing and
requires byte-identical detections and embeddings, including at least one
positive detection. Run during a quiet period because both models share
the same hardware. This measures agreement with a working reference and
round-trip latency, excluding preprocessing. It cannot establish accuracy
on unseen examples.

To exercise automatic recovery, terminate only the test jobs, verify the
new PIDs, wait for readiness and repeat the comparison. The replay sends
pixels before the first YOLO handshake.

```sh
for name in detector arcface; do
  launchctl kill SIGKILL "$domain/com.smarthome.$name.test"
done
# Wait for both jobs to restart before replaying.
docker exec -i frigate python3 - < test/compare_workers.py
for name in detector arcface; do
  launchctl bootout "$domain/com.smarthome.$name.test"
done
```

## Profile a staged YOLO worker

Set `timing_v1` to JSON `true` in a normal inference header to request
durations in the reply header. The `timing_v1` object contains `decode_ns`
(header parsing and input normalization), `model_ns` (ONNX Runtime session
execution) and `post_ns` (detection post-processing). The detection bytes
are unchanged. Older workers and unsuccessful requests can omit the field.

With the test agents running, execute from the fork root. The replay reads
up to 32 Frigate event thumbnails in memory. It sends each to the live
detector once as a reference, checks for positive detections, then requires
byte-identical results during staged timing. Run outside live trace windows.
Expect some competition for compute while the replay runs.

```sh
(
  sed '/^if __name__ == "__main__":/,$d' test/compare_workers.py
  sed '/^from compare_workers import /d' test/profile_detector.py
) | docker exec -i frigate python3 - --ports 15555 --passes 2 --contention
```

Omit `--contention` to run without ArcFace. This option compares the first
test detector alone with a synthetic ArcFace request sent just before YOLO
on each paired trial. Add other staged YOLO ports after `15555` to rotate
the test order. `--gaps 0 70 180` sets the pauses in milliseconds after the
previous reply across all workers. Reported totals exclude these pauses.
Residual time includes transport, scheduling and untimed code in both
processes. Live camera activity can influence all measurements.

## Direct CoreML for YOLO

The optional LaunchAgent backend calls Apple's MLModel prediction API through
a small Objective-C library. It uses the exact MLProgram that the pinned ONNX
Runtime CoreML provider compiles for the staged weights, with all compute
units enabled. There is no second conversion, quantization, change in NMS
or replacement of the uint8 transport. The supported model has one float32
input (`images`, 1 × 3 × 640 × 640) and one float32 output (`output0`,
1 × 84 × 8400). The interactive app and ArcFace are unaffected.

To test on Apple Silicon with Xcode Command Line Tools installed, follow the
staging instructions above with a fresh release directory and add
`--native-yolo` to the `stage_workers.py` command. This builds the bridge
inside the staged release. Keep each release and its cache private and
immutable. Re-stage after a model or runtime change. The worker checks the
staged model digest, cache location, single-program layout, feature types
and exact raw predictions for two synthetic inputs before binding. This
depends on the current provider cache format. Keep ONNX Runtime installed.
If the bridge, cache or startup tests fail, the original session remains
active. A direct execution error retries the same input using that session
and disables direct prediction for the remaining session lifetime.

Start the staged detector on 15555 as above. Verify the startup message
`Direct CoreML YOLO active`. A normal model handshake reuses that session.
A new model load returns to ONNX Runtime. Only profiled inference responses
that actually ran directly include `native_coreml: true`.

### Verify raw outputs locally

From the fork root, pipe the binary event and camera inputs straight to
the checker on the same Mac. Never log or save the stream. The checker
compares all raw float32 bytes and final detections with the reference
session, rejects silent fallback and requires positive examples.

```bash
set -o pipefail
(
  sed '/^if __name__ == "__main__":/,$d' test/compare_workers.py
  sed '/^from compare_workers import /d' test/native_inputs.py
) | docker exec -i frigate python3 - | "$py" -B test/check_native_yolo.py "$release"
```

For paired performance tests, also start a separate reference test worker
from a release staged without the native option. Give its temporary plist
a distinct label and port (15557 here). Keep the live worker on 5555.
Use the profiling command above with
`--ports 15557 15555 --native-port 15555 --gaps 0 70 180 --passes 3`,
then repeat with the port and gap lists reversed. The backend flag fails
the replay if the staged native worker silently falls back. Check both
typical and tail latency before promotion. Boot out both test jobs when
finished. To revert, restore the previous detector plist or stage another
release without the flag.

## Activate or roll back

Switching interrupts inference briefly. After approval, use the following
for an existing pair of jobs. The helper saves both plists in a new
directory, switches one job at a time and checks each process owns its
expected loopback listener. It attempts restoration on startup failure.
Verify actual inference in Frigate after the switch.

```sh
backup="$base/backups/$(date +%Y%m%d-%H%M%S)"
"$py" -B macos/activate_workers.py "$release" --backup "$backup"
launchctl print "$domain/com.smarthome.detector"
launchctl print "$domain/com.smarthome.arcface"
tail "$HOME/Library/Logs/FrigateDetector/"{DetectorAgent,ArcFace}.log
```

For rollback, supply the saved directory as the source and choose a new
backup path. Preserve prior runtimes, model snapshots and keys for as long
as you need that rollback.

```sh
"$py" -B macos/activate_workers.py "$backup" --backup "$base/backups/reverted-$(date +%Y%m%d-%H%M%S)"
```

For a first install with no existing jobs, turn off the interactive app's
Open at Login entry and ensure both ports are free. Install only the two
production plists from the release into `~/Library/LaunchAgents` with mode
0600 and bootstrap each using `launchctl bootstrap "$domain" "$plist"`.

## Optional second YOLO worker

For sustained region backlogs, Frigate can dispatch from its shared queue
to two independent instances of the **same** ONNX Runtime CoreML detector.
Each has its own loopback REP socket, process, session and model cache.
A camera waits for its current region before submitting another. No request
is broadcast or batched. The second worker has its own launchd restart
policy. It uses 5557 in production and 15557 in staging. ArcFace stays on
5556. The interactive app and single-worker installation are unchanged.

Test first. Concurrent inference can increase individual request time and
compete with face recognition. Compare completed regions per second, camera
processing and skips under comparable motion. Lower latency under light
load alone does not establish an improvement.

### Stage and compare

Set `release` to the primary release and `py` to its venv Python as above.
Keep the existing primary and its model available. Choose a fresh path for
`second`. The staging tool checks the primary Python path, receiver code
and copied weight digest, and inherits the primary timing socket if enabled.
It stages only YOLO and requires the standard ONNX Runtime worker.

```sh
umask 077
second="$base/releases/parallel-$(date +%Y%m%d-%H%M%S)"
"$py" -B macos/stage_secondary.py "$second" --primary "$release"
domain="gui/$(id -u)"
label=com.smarthome.detector-secondary
launchctl bootstrap "$domain" "$second/$label.test.plist"
```

Start the primary and ArcFace test agents as described above. Wait until
all test listeners are ready. From the fork root, use Bash with pipefail.
These replays run only on test ports, use the local Frigate API and gallery,
and keep images, vectors and identity results in memory. They compete with
production for hardware. The eight-request backlog estimate assumes a
continuously occupied FIFO and is separate from measured ZMQ round trips.

```bash
set -o pipefail
(
  sed '/^if __name__ == "__main__":/,$d' test/compare_workers.py
  sed '/^from compare_workers import /d' test/profile_parallel.py
) | docker exec -i frigate python3 - --rounds 4 --count 128

(
  sed '/^if __name__ == "__main__":/,$d' test/compare_workers.py
  sed '/^from compare_workers import /d; /^def main():/,$d' test/profile_parallel.py
  sed '/^from compare_workers import /d; /^from profile_parallel import /d' test/profile_parallel_faces.py
) | docker exec -i frigate python3 -
```

The first replay requires positive reference detections and compares the
complete output bytes. The second alternates one and two busy workers,
checks every YOLO reply, and compares ArcFace vectors, labels, scores and
weighted votes. Neither test establishes accuracy on unseen data.

### Activate and revert

Unload the three test jobs after verification. For first activation,
ensure 5557 is free and no secondary plist exists. Install only the new
job and verify its loopback listener before enabling a second Frigate
detector. Preserve the first worker, its configuration and ArcFace.

```sh
target="$HOME/Library/LaunchAgents/$label.plist"
test ! -e "$target" && install -m 600 "$second/$label.plist" "$target" &&
  launchctl bootstrap "$domain" "$target"
/usr/sbin/lsof -nP -iTCP:5557 -sTCP:LISTEN
```

Duplicate the existing ZMQ entry under Frigate's `detectors`, give the
copy a unique name, and change only its endpoint port to 5557. Validate
and restart Frigate. Confirm two initialized detectors, matching weights,
healthy streams and fresh recordings. When upgrading the primary, restage
the secondary from the same release and recheck parity before enabling
both. For rollback, remove the second detector from Frigate first, validate,
restart and verify the remaining detector, then boot out the secondary
job and move its plist outside LaunchAgents. Never leave a configured
consumer pointing to a missing server.
