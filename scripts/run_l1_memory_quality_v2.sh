#!/usr/bin/env bash
# Compatibility alias: v2 was superseded before formal M+ launch.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_l1_memory_quality_v3.sh" "$@"
