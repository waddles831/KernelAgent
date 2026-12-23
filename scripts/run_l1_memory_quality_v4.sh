#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/data/root/venvs/kernelagent/bin/python3.10}"
: "${BASELINE_BATCH:?Set BASELINE_BATCH to the preserved M- full batch}"
exec "$PYTHON" "$ROOT/scripts/run_memory_quality_campaign.py" --baseline-batch "$BASELINE_BATCH" --gpu-pool "${GPU_POOL:-3,0,1,2}" "$@"
