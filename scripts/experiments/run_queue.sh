#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/experiments/run_queue.sh GPU_ID CONFIG [CONFIG ...]"
  exit 2
fi

gpu_id="$1"
shift
export CUDA_VISIBLE_DEVICES="$gpu_id"
log_dir="experiments/queue_logs/gpu${gpu_id}"
mkdir -p "$log_dir"

for config in "$@"; do
  name="$(basename "$config" .yaml)"
  log_path="$log_dir/${name}.log"
  echo "Starting $config on physical GPU $gpu_id"
  python train.py --config "$config" 2>&1 | tee "$log_path"
done
