#!/bin/bash
# Loopback-only C1 demo. Does not use the Pi tunnel, SSH or the kiosk services.
set -eu
cd "$(dirname "$0")/pbl6-vsl-gloss-sentence-flow/slr-m2"
python=../../m1/.venv-m1/bin/python
port=${C1_LOCAL_PORT:-18765}
if ! [[ $port =~ ^[1-9][0-9]{0,4}$ ]] || ((port < 1024 || port > 65533)); then
  echo "C1_LOCAL_PORT must be between 1024 and 65533" >&2
  exit 2
fi
vision_port=$((port+2))
vision=http://127.0.0.1:$vision_port
demo=http://127.0.0.1:$port
smoke=0
if [[ ${1:-} == --smoke ]]; then smoke=1; shift; fi
case "$*" in
  "") set -- --resample-25 ;;
  --native-fps) set -- ;;
  --arms-only) set -- --arms-only --resample-25 ;;
  --legacy) ;;
  *) echo "Usage: $0 [--smoke] [--native-fps|--arms-only|--legacy]" >&2; exit 2 ;;
esac

cleanup() {
  for pid in ${edge_pid:-} ${vision_pid:-}; do
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
ready() {
  for attempt in {1..100}; do
    if ! kill -0 "$1" 2>/dev/null; then echo "Service exited before startup" >&2; return 1; fi
    if curl --noproxy '*' -fs --max-time 1 "$2" >/dev/null; then return; fi
    sleep .2
  done
  echo "Timeout waiting for $2" >&2
  return 1
}
"$python" - "$port" "$vision_port" <<'PY'
import socket
import sys
for port in map(int, sys.argv[1:]):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
PY
if [[ ${1:-} == "" || ${1:-} == --resample-25 ]]; then
  "$python" -c 'from deployment.m1.live_tcn import session; session()'
fi
"$python" -m deployment.m2.vision_backend --host 127.0.0.1 --port "$vision_port" --no-fallback-classifier &
vision_pid=$!
ready "$vision_pid" "$vision/api/vision/health"
"$python" ../../../handoff/auto20-c1-pi4/serve_c1_pair.py \
  --bundle-root ../../../outputs/c1_precision/bundle --vision-url "$vision" --port "$port" "$@" &
edge_pid=$!
ready "$edge_pid" "$demo/api/health"
echo "Local demo at $demo. Press Ctrl+C to stop."
if [[ "$smoke" == 1 ]]; then
  curl --noproxy '*' -fsS "$demo/api/health"
  echo
  exit 0
fi
while kill -0 "$vision_pid" 2>/dev/null && kill -0 "$edge_pid" 2>/dev/null; do sleep 1; done
