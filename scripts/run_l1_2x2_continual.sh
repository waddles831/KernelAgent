#!/usr/bin/env bash
set -euo pipefail

# Full L1, online cross-task learning. No Docker, frozen snapshot or seed reuse.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/data/root/venvs/kernelagent/bin/python3.10}"
KERNELBENCH_PATH="${KERNELBENCH_PATH:-$REPO_ROOT/../KernelBench}"
GPU_ID="${GPU_ID:-0}"
REPEATS="${REPEATS:-3}"
SEED="${SEED:-42}"
MODEL="${MODEL:-deepseek-flash}"
API_BASE_URL="${API_BASE_URL:-https://api.deepseek.com}"
API_KEY_ENV="${API_KEY_ENV:-DEEPSEEK_API_KEY}"
BATCH_NAME="${BATCH_NAME:-l1_2x2_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
DRY_RUN=0
FOREGROUND=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --foreground) FOREGROUND=1 ;;
    -h|--help)
      cat <<'HELP'
Usage: scripts/run_l1_2x2_continual.sh [--dry-run] [--foreground]
Default: launch the complete serial workflow in a detached session.
--dry-run: print the full plan without GPU/model calls or writing artifacts.
--foreground: run in this shell (useful under a job scheduler).
Environment: PY, KERNELBENCH_PATH, GPU_ID (0/1), REPEATS (default 3),
SEED (default 42), MODEL, API_BASE_URL, API_KEY_ENV, BATCH_NAME.
Each repeat runs all four arms; every continual store starts empty.
HELP
      exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done
[[ "$GPU_ID" =~ ^[01]$ ]] || { echo 'GPU_ID must be 0 or 1' >&2; exit 2; }
[[ "$REPEATS" =~ ^[1-9][0-9]*$ && "$SEED" =~ ^[0-9]+$ ]] || {
  echo 'REPEATS must be positive; SEED must be nonnegative' >&2; exit 2;
}
[[ "$BATCH_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,59}$ ]] || {
  echo 'BATCH_NAME must be 1–60 safe filename characters' >&2; exit 2;
}
[[ -x "$PY" ]] || { echo "Interpreter not found: $PY" >&2; exit 2; }
cd "$REPO_ROOT"
export LITELLM_LOCAL_MODEL_COST_MAP="${LITELLM_LOCAL_MODEL_COST_MAP:-True}"
export PY KERNELBENCH_PATH GPU_ID REPEATS SEED MODEL API_BASE_URL API_KEY_ENV BATCH_NAME
BATCH_DIR="$REPO_ROOT/runs/$BATCH_NAME"
export BATCH_DIR DRY_RUN

# Generate resolved configs from the tracked templates; never modify templates.
# The runner sorts task IDs numerically, so all arms use that same order.
prepare_plan() {
  "$PY" - <<'PY'
import json, os, re
from pathlib import Path
from kernelbench_runner.config import RunnerConfig

root = Path(os.environ['KERNELBENCH_PATH']).resolve()
level = root / 'KernelBench' / 'level1'
if not level.is_dir():
    level = root / 'level1'
ids = sorted(int(p.name.split('_', 1)[0]) for p in level.glob('*.py')
             if re.match(r'^\d+_', p.name))
if not ids or len(ids) != len(set(ids)):
    raise SystemExit('Missing or duplicate numbered L1 tasks')
batch = Path(os.environ['BATCH_DIR'])
dry = os.environ['DRY_RUN'] == '1'
arms = [('o_minus_m_minus', False, 'off'),
        ('o_minus_m_plus', False, 'continual'),
        ('o_plus_m_minus', True, 'off'),
        ('o_plus_m_plus', True, 'continual')]
plan = {'protocol': 'full-l1-continual-2x2', 'task_ids': ids,
        'order': 'ascending task ID', 'paired_starting_kernels': False, 'runs': []}
for repeat in range(1, int(os.environ['REPEATS']) + 1):
    for arm, optimize, mode in arms:
        name = f'r{repeat:02d}_{arm}'
        config = json.loads(Path('configs/memory_control_off.json').read_text())
        config.update(experiment_name=name, kernelbench_path=str(root),
                      output_root=str(batch / 'experiments'),
                      model=os.environ['MODEL'], api_base_url=os.environ['API_BASE_URL'],
                      api_key_env=os.environ['API_KEY_ENV'], gpu_id=int(os.environ['GPU_ID']),
                      random_seed=int(os.environ['SEED']) + repeat - 1,
                      task_ids=ids, task_range=None, optimize=optimize, memory_mode=mode,
                      memory_dir=str(batch / 'memory' / name),
                      memory_snapshot_dir=None, memory_snapshot_label=None,
                      memory_record_generation_traces=True, starting_kernel_root=None)
        RunnerConfig(**config).validate()
        path = batch / 'configs' / f'{name}.json'
        plan['runs'].append({'name': name, 'config': str(path), 'optimize': optimize,
                             'memory_mode': mode, 'seed': config['random_seed']})
        print(f'{name}: {len(ids)} tasks, optimize={optimize}, memory={mode}, '
              f'seed={config["random_seed"]}')
        if not dry:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, indent=2) + '\n')
print('Task IDs:', ','.join(map(str, ids)))
print('Artifacts:', batch)
if not dry:
    (batch / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
PY
}

if (( DRY_RUN )); then
  prepare_plan
  exit 0
fi

if (( ! FOREGROUND )); then
  # Validate before detaching. mkdir atomically prevents accidental reuse.
  DRY_RUN=1 prepare_plan
  mkdir -p "$REPO_ROOT/runs"
  mkdir "$BATCH_DIR"
  command -v setsid >/dev/null
  setsid bash "$REPO_ROOT/scripts/run_l1_2x2_continual.sh" --foreground \
    >"$BATCH_DIR/launcher.log" 2>&1 </dev/null &
  echo "$!" >"$BATCH_DIR/launcher.pid"
  echo "Launched PID $!; monitor: tail -f '$BATCH_DIR/launcher.log'"
  exit 0
fi

mkdir -p "$BATCH_DIR"
[[ ! -e "$BATCH_DIR/plan.json" ]] || { echo 'Batch already prepared; use a new BATCH_NAME' >&2; exit 2; }
trap 'code=$?; echo "$code" >"$BATCH_DIR/exit_code"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
prepare_plan

# Reject an unavailable optimization factor, including NCU permission failures.
# Checking ncu --version alone would miss ERR_NVGPUCTRPERM.
command -v nvidia-smi >/dev/null
command -v ncu >/dev/null
check_idle() {
  local state attempt
  # Utilization is a sampled window and may still include our preceding probe.
  for ((attempt=1; attempt<=12; attempt++)); do
    state="$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)"
    if awk -F, '$1+0 <= 100 && $2+0 == 0 {ok=1} END {exit !ok}' <<<"$state"; then
      return
    fi
    echo "Waiting for GPU $GPU_ID to settle ($state), check $attempt/12"
    sleep 5
  done
  echo "GPU $GPU_ID remains busy ($state); stopping" >&2
  exit 1
}
check_idle
cat >"$BATCH_DIR/ncu_probe.py" <<'PY'
import torch, triton
assert torch.cuda.is_available(), 'CUDA unavailable'
x = torch.randn(256, 256, device='cuda')
y = x @ x
torch.cuda.synchronize()
print('Torch', torch.__version__, 'Triton', triton.__version__)
PY
CUDA_VISIBLE_DEVICES="$GPU_ID" ncu --set basic --target-processes all \
  "$PY" "$BATCH_DIR/ncu_probe.py" >"$BATCH_DIR/ncu_preflight.log" 2>&1 || {
    echo "NCU preflight failed; see $BATCH_DIR/ncu_preflight.log" >&2; exit 1;
  }
if rg -q 'ERR_|No kernels were profiled' "$BATCH_DIR/ncu_preflight.log"; then
  echo "NCU did not profile successfully; see $BATCH_DIR/ncu_preflight.log" >&2
  exit 1
fi

for ((repeat=1; repeat<=REPEATS; repeat++)); do
  for arm in o_minus_m_minus o_minus_m_plus o_plus_m_minus o_plus_m_plus; do
    printf -v name 'r%02d_%s' "$repeat" "$arm"
    check_idle
    echo "[$(date -u +%FT%TZ)] Starting $name"
    "$PY" -u scripts/monitor_l1_run.py --config "$BATCH_DIR/configs/$name.json" \
      >"$BATCH_DIR/$name.log" 2>&1
    if [[ "$arm" == *_m_plus ]]; then
      "$PY" -m kernelbench_runner.memory_cli report \
        --store "$BATCH_DIR/memory/$name" --output "$BATCH_DIR/${name}_memory_report.json" \
        >"$BATCH_DIR/${name}_memory_report.log" 2>&1
    fi
    echo "[$(date -u +%FT%TZ)] Finished $name"
  done
done
"$PY" -m kernelbench_runner.memory_cli inspect-runs \
  --output-root "$BATCH_DIR/experiments" --output "$BATCH_DIR/coverage.json" \
  >"$BATCH_DIR/coverage.log" 2>&1
echo "Complete: $BATCH_DIR (inspect per-task statuses; runner success does not imply every task passed)"
