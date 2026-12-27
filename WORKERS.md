# Maintaining the Apple Silicon workers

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

ArcFace uses ZMQ CURVE and a model digest. The request consists of the
32-byte SHA-256 digest followed by one little-endian float32 NCHW tensor
of shape (1, 3, 112, 112) normalized to [-1, 1]. The reply contains 512
float32 values. Invalid requests get an empty response. It requires a
compatible Frigate client. Face alignment, enrollment, scoring, decision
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
