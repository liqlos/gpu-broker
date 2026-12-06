#!/bin/bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
CONFIG=$HERE/../../config
NAME=gpu-memprobe-llamacpp
PORT=18072
OUT=${GPUQ_CHECKPOINT_DIR:-/tmp}/memprobe
mkdir -p "$OUT"
DEV=${CUDA_VISIBLE_DEVICES:-0,1}
finish() {
  docker logs "$NAME" > "$OUT/server.log" 2>&1
  docker stop -t 30 "$NAME" > /dev/null 2>&1
  docker logs "$NAME" > "$OUT/server_exit.log" 2>&1
  docker rm -f "$NAME" > /dev/null 2>&1
}
trap 'finish; exit 143' TERM INT
docker rm -f "$NAME" > /dev/null 2>&1
SPEC=$("$HERE/../../.venv/bin/python" -I "$HERE/spec.py" "$CONFIG" "${1:-}") || exit 2
eval "docker run --detach --name $NAME --restart no --init --gpus '\"device=$DEV\"' --publish 127.0.0.1:$PORT:8080 $SPEC -v ${MEMPROBE_EXTRA:-}" || exit 3
for i in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = "true" ] || break
  sleep 5
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_loaded.txt"
python3 -I "$HERE/quick.py" "http://127.0.0.1:$PORT" > "$OUT/quick.txt" 2>&1
finish
grep -iE "MiB|buffer size|kv_cache|memory_breakdown|compute|offloaded|n_ctx|draft" "$OUT/server_exit.log" | head -150 > "$OUT/memory.log"
cat "$OUT/gpu_loaded.txt" "$OUT/quick.txt" "$OUT/memory.log" > "${GPUQ_RESULT_FILE:-/dev/null}"
