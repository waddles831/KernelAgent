#!/usr/bin/env bash
set -euo pipefail

# Fixed stratified pilot; 16 tasks x four arms = 64 task executions.
# Keep dataset shapes unchanged and start each memory store empty.
# 1: GEMM; 5: elementwise; 40: LayerNorm; 42: pooling;
# 47/49: sum/max reductions; 63: Conv2d; 64: ConvTranspose1d;
# 82/83: related depthwise convolutions; 88: GELU; 89: scan;
# 95: cross entropy; 97: attention; 98/99: KL / triplet loss.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TASK_IDS='1,5,40,42,47,49,63,64,82,83,88,89,95,97,98,99'
export REPEATS=1 OPTIMIZATION_ROUNDS=3 FAIR_COMPARISON=1 BASELINE_RUN=''
if [[ -n "${PILOT_SERIAL_GPU:-}" ]]; then
  export GPU_ID="$PILOT_SERIAL_GPU" GPU_IDS=''
else
  export GPU_IDS="${GPU_IDS:-0,1,2,3}"
fi
export GPU_WAIT_SECONDS="${GPU_WAIT_SECONDS:-86400}"
export BATCH_NAME="${BATCH_NAME:-l1_2x2_pilot_v10_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
exec bash "$ROOT/scripts/run_l1_2x2_continual.sh" "$@"
