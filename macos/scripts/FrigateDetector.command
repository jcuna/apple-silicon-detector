#!/bin/zsh
# Standalone mode. The supervised workers use stage_workers.py instead.
set -euo pipefail
umask 077
payload="${0:A:h}"
support="$HOME/Library/Application Support/FrigateDetector/standalone"
logs="$HOME/Library/Logs/FrigateDetector"
mkdir -p "$support/detector" "$logs"
export ORT_DISABLE_TELEMETRY=1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if (( $# == 0 )) && /usr/sbin/lsof -nP -iTCP:5555 -sTCP:LISTEN >/dev/null; then
  echo "Port 5555 is already in use. Leave the running detector in place."
  exit 0
fi
if ! command -v python3.11 >/dev/null; then
  echo "Install Python 3.11 for Apple Silicon, then reopen the app." >&2
  exit 1
fi
cd "$support"
if [[ ! -x venv/bin/python3 ]]; then
  python3.11 -m venv venv
fi
if ! cmp -s "$payload/requirements.txt" installed.txt || ! venv/bin/python3 -c 'import cv2,numpy,onnxruntime,zmq' 2>/dev/null; then
  venv/bin/python3 -m pip install --only-binary=:all: -r "$payload/requirements.txt"
  cp "$payload/requirements.txt" installed.txt
fi
cp "$payload"/detector/{model_util,zmq_onnx_client}.py detector/
echo "FrigateDetector from jcuna/apple-silicon-detector. Press Ctrl+C to stop."
venv/bin/python3 -B -u detector/zmq_onnx_client.py --model AUTO "$@" 2>&1 | tee -a "$logs/Standalone.log"
