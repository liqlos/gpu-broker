#!/bin/bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
CONFIG=${GPU_BROKER_CONFIG:-$HERE/../../config}
NAME=gpu-smoke-llamacpp
PORT=18071
OUT=${GPUQ_CHECKPOINT_DIR:-/tmp}/smoke
mkdir -p "$OUT"
DEV=${CUDA_VISIBLE_DEVICES:-0,1}

finish() {
  docker logs "$NAME" > "$OUT/server.log" 2>&1
  docker stop -t 60 "$NAME" > /dev/null 2>&1
  docker rm -f "$NAME" > /dev/null 2>&1
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$OUT/gpu_after.txt"
}
trap 'finish; exit 143' TERM INT

docker rm -f "$NAME" > /dev/null 2>&1
SPEC=$("$HERE/../../.venv/bin/python" -I "$HERE/spec.py" "$CONFIG" "${1:-}") || exit 2
eval "docker run --detach --name $NAME --restart no --init --gpus '\"device=$DEV\"' --publish 127.0.0.1:$PORT:8080 $SPEC" || exit 3

export GPU_SMOKE_MODEL=$("$HERE/../../.venv/bin/python" -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader; c=config_loader.load(sys.argv[2]); n=sys.argv[3] or c["model_aliases"].get("local"); s=c["container_runtime"]["models"][n]; print(s.get("served_model_id") or n)' "$HERE/../../src" "$CONFIG" "${1:-}")
python3 -I "$HERE/probe.py" "http://127.0.0.1:$PORT" "$NAME" "$OUT"
CODE=$?
finish
grep -iE "kv_cache|KV buffer|compute buffer|model buffer|n_ctx|n_slots|mtp|draft|spec|offload|load_tensors|fit|projector|mmproj" "$OUT/server.log" | head -120 > "$OUT/server_key.log"
exit $CODE
