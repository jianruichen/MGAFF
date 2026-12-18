#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: bash scripts/experiments/robustness_suite.sh GPU_ID LABEL CHECKPOINT FUSION_MODE [DATA_ZIP]"
  exit 2
fi

gpu_id="$1"
label="$2"
checkpoint="$3"
fusion_mode="$4"
data_zip="${5:-data.zip}"
output_root="experiments/robustness/$label"
mkdir -p "$output_root"
export CUDA_VISIBLE_DEVICES="$gpu_id"

for degradation in noise blur haze contrast; do
  for severity in 1 2 3; do
    python scripts/experiments/evaluate_checkpoint.py \
      --checkpoint "$checkpoint" \
      --fusion-mode "$fusion_mode" \
      --year 2014 \
      --data "$data_zip" \
      --degradation "$degradation" \
      --severity "$severity" \
      --output-dir "$output_root/${degradation}_s$severity"
  done
done
