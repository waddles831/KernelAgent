#!/usr/bin/env bash
set -euo pipefail

# Full L1, online cross-task learning. No Docker, frozen snapshot or seed reuse.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/data/root/venvs/kernelagent/bin/python3.10}"
KERNELBENCH_PATH="${KERNELBENCH_PATH:-$REPO_ROOT/../KernelBench}"
GPU_ID="${GPU_ID:-0}"
GPU_IDS="${GPU_IDS:-}"
GPU_POOL="${GPU_POOL:-}"
GPU_WAIT_SECONDS="${GPU_WAIT_SECONDS:-600}"
REPEATS="${REPEATS:-1}"
OPTIMIZATION_ROUNDS="${OPTIMIZATION_ROUNDS:-3}"
# Reuse an already running/completed O-M- arm when reducing an experiment.
BASELINE_RUN="${BASELINE_RUN:-}"
FAIR_COMPARISON="${FAIR_COMPARISON:-1}"
TASK_IDS="${TASK_IDS:-}"
SEED="${SEED:-42}"
MODEL="${MODEL:-deepseek-flash}"
API_BASE_URL="${API_BASE_URL:-https://api.deepseek.com}"
API_KEY_ENV="${API_KEY_ENV:-DEEPSEEK_API_KEY}"
BATCH_NAME="${BATCH_NAME:-l1_2x2_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
DRY_RUN=0
FOREGROUND=0
RESUME_PENDING=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --foreground) FOREGROUND=1 ;;
    --resume-pending) RESUME_PENDING=1 ;;
    -h|--help)
      cat <<'HELP'
Usage: scripts/run_l1_2x2_continual.sh [--dry-run] [--foreground]
Default: launch the complete serial workflow in a detached session.
--dry-run: print the full plan without GPU/model calls or writing artifacts.
--foreground: run in this shell (useful under a job scheduler).
--resume-pending: with --foreground, reuse a prepared batch with no started arms.
Environment: PY, KERNELBENCH_PATH, GPU_ID (0/1/2/3), REPEATS (default 1),
SEED (default 42), MODEL, API_BASE_URL, API_KEY_ENV, BATCH_NAME.
OPTIMIZATION_ROUNDS (default 3); BASELINE_RUN may reference an existing
O-M- run directory for REPEATS=1. Only the other three arms are then launched.
Each repeat runs all four arms; every continual store starts empty.
GPU_IDS=0,1,2,3 assigns one arm per GPU and runs the four arms concurrently.
This mode requires REPEATS=1 and no BASELINE_RUN.
GPU_POOL=3,0,1,2 assigns queued whole arms dynamically to available GPUs.
It requires REPEATS=1, no GPU_IDS, and no BASELINE_RUN. One availability
sample precedes NCU; only after NCU do four consecutive idle samples apply.
GPU_WAIT_SECONDS sets the maximum idle wait per check (default 600 seconds).
GPU sampling is every 60 seconds; launch requires four consecutive quiet
samples (spanning 3 minutes), <=512MiB, zero utilization, no compute processes.
FAIR_COMPARISON=1 (default) enables per-repeat shared response replay, ordered candidate
selection, and the FP32/IEEE candidate contract. Requires a fresh batch.
TASK_IDS optionally selects explicit comma-separated IDs instead of full L1.
HELP
      exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done
[[ "$GPU_ID" =~ ^[0-3]$ ]] || { echo 'GPU_ID must be 0, 1, 2 or 3' >&2; exit 2; }
if [[ -n "$GPU_POOL" ]]; then
  [[ "$GPU_POOL" =~ ^[0-3](,[0-3])*$ && -z "$GPU_IDS" && "$REPEATS" == 1 && -z "$BASELINE_RUN" ]] || {
    echo 'GPU_POOL requires distinct IDs 0–3, REPEATS=1, no GPU_IDS and no BASELINE_RUN' >&2; exit 2;
  }
  IFS=, read -r -a POOL_GPUS <<<"$GPU_POOL"
  [[ "$(printf '%s\n' "${POOL_GPUS[@]}" | sort -u | wc -l)" == "${#POOL_GPUS[@]}" ]] || {
    echo 'GPU_POOL must be distinct' >&2; exit 2;
  }
fi
if [[ -n "$GPU_IDS" ]]; then
  [[ "$GPU_IDS" =~ ^[0-3],[0-3],[0-3],[0-3]$ && "$REPEATS" == 1 && -z "$BASELINE_RUN" ]] || {
    echo 'GPU_IDS requires four distinct IDs (0–3), REPEATS=1, and no BASELINE_RUN' >&2; exit 2;
  }
  IFS=, read -r -a ARM_GPUS <<<"$GPU_IDS"
  [[ "$(printf '%s\n' "${ARM_GPUS[@]}" | sort -u | wc -l)" == 4 ]] || {
    echo 'GPU_IDS must be distinct' >&2; exit 2;
  }
else
  ARM_GPUS=("$GPU_ID")
fi
[[ "$REPEATS" =~ ^[1-9][0-9]*$ && "$SEED" =~ ^[0-9]+$ ]] || {
  echo 'REPEATS must be positive; SEED must be nonnegative' >&2; exit 2;
}
[[ "$OPTIMIZATION_ROUNDS" =~ ^[1-9][0-9]*$ ]] || {
  echo 'OPTIMIZATION_ROUNDS must be positive' >&2; exit 2;
}
[[ "$GPU_WAIT_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
  echo 'GPU_WAIT_SECONDS must be positive' >&2; exit 2;
}
[[ -z "$BASELINE_RUN" || "$REPEATS" == 1 ]] || {
  echo 'BASELINE_RUN requires REPEATS=1' >&2; exit 2;
}
[[ "$FAIR_COMPARISON" =~ ^[01]$ && ( "$FAIR_COMPARISON" == 0 || -z "$BASELINE_RUN" ) ]] || {
  echo 'FAIR_COMPARISON must be 0 or 1 and cannot reuse a legacy baseline' >&2; exit 2;
}
[[ "$BATCH_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,59}$ ]] || {
  echo 'BATCH_NAME must be 1–60 safe filename characters' >&2; exit 2;
}
[[ -x "$PY" ]] || { echo "Interpreter not found: $PY" >&2; exit 2; }
cd "$REPO_ROOT"
export LITELLM_LOCAL_MODEL_COST_MAP="${LITELLM_LOCAL_MODEL_COST_MAP:-True}"
export PY KERNELBENCH_PATH GPU_ID REPEATS SEED MODEL API_BASE_URL API_KEY_ENV BATCH_NAME
export OPTIMIZATION_ROUNDS BASELINE_RUN
export GPU_IDS
export GPU_POOL
export GPU_WAIT_SECONDS
export FAIR_COMPARISON
export TASK_IDS
BATCH_DIR="$REPO_ROOT/runs/$BATCH_NAME"
export BATCH_DIR DRY_RUN

# Generate resolved configs from the tracked templates; never modify templates.
# The runner sorts task IDs numerically, so all arms use that same order.
prepare_plan() {
  "$PY" - <<'PY'
import json, os, re
from pathlib import Path
from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.fairness import FAIRNESS_PROTOCOL

root = Path(os.environ['KERNELBENCH_PATH']).resolve()
level = root / 'KernelBench' / 'level1'
if not level.is_dir():
    level = root / 'level1'
ids = sorted(int(p.name.split('_', 1)[0]) for p in level.glob('*.py')
             if re.match(r'^\d+_', p.name))
if not ids or len(ids) != len(set(ids)):
    raise SystemExit('Missing or duplicate numbered L1 tasks')
selection = os.environ['TASK_IDS']
if selection:
    if not re.fullmatch(r'[1-9][0-9]*(,[1-9][0-9]*)*', selection):
        raise SystemExit('TASK_IDS must be comma-separated positive integers')
    requested = [int(value) for value in selection.split(',')]
    if len(set(requested)) != len(requested) or not set(requested) <= set(ids):
        raise SystemExit('TASK_IDS contains duplicate or unavailable tasks')
    ids = sorted(requested)
batch = Path(os.environ['BATCH_DIR'])
dry = os.environ['DRY_RUN'] == '1'
arms = [('o_minus_m_minus', False, 'off'),
        ('o_minus_m_plus', False, 'continual'),
        ('o_plus_m_minus', True, 'off'),
        ('o_plus_m_plus', True, 'continual')]
plan = {'protocol': 'full-l1-continual-2x2', 'task_ids': ids,
        'order': 'ascending task ID', 'paired_starting_kernels': False, 'runs': []}
if selection:
    plan['protocol'] = 'representative-l1-continual-2x2'
baseline = Path(os.environ['BASELINE_RUN']).resolve() if os.environ['BASELINE_RUN'] else None
baseline_config = json.loads((baseline / 'config.json').read_text()) if baseline else None
gpu_ids = [int(g) for g in os.environ['GPU_IDS'].split(',')] if os.environ['GPU_IDS'] else None
plan['execution'] = 'parallel-one-arm-per-gpu' if gpu_ids else 'serial'
if os.environ['GPU_POOL']:
    plan['execution'] = 'dynamic-whole-arm-on-idle-gpu'
    plan['gpu_pool'] = [int(g) for g in os.environ['GPU_POOL'].split(',')]
from urllib.parse import urlparse
from urllib.request import proxy_bypass
api_host = urlparse(os.environ['API_BASE_URL']).hostname or ''
plan['api_transport'] = {'host': api_host, 'environment_proxy_bypassed': proxy_bypass(api_host)}
fair = os.environ['FAIR_COMPARISON'] == '1'
plan['fairness_protocol'] = FAIRNESS_PROTOCOL if fair else 'legacy'
from utils.providers.phase_policy import POLICY_VERSION, PROFILES
calibrated = fair and api_host == 'api.deepseek.com'
plan['llm_policy'] = {'version': POLICY_VERSION, 'profiles': PROFILES, 'transport_retries': 1} if calibrated else {'version': 'legacy'}
print(f'Protocol: {plan["fairness_protocol"]}; repeats={os.environ["REPEATS"]}; '
      f'optimization_rounds={os.environ["OPTIMIZATION_ROUNDS"]}; '
      f'llm_policy={plan["llm_policy"]["version"]}')
for repeat in range(1, int(os.environ['REPEATS']) + 1):
    for arm_index, (arm, optimize, mode) in enumerate(arms):
        name = f'r{repeat:02d}_{arm}'
        config = json.loads(Path('configs/memory_control_off.json').read_text())
        config.update(experiment_name=name, kernelbench_path=str(root),
                      output_root=str(batch / 'experiments'),
                      model=os.environ['MODEL'], api_base_url=os.environ['API_BASE_URL'],
                      api_key_env=os.environ['API_KEY_ENV'],
                      gpu_id=gpu_ids[arm_index] if gpu_ids else int(os.environ['GPU_ID']),
                      random_seed=int(os.environ['SEED']) + repeat - 1,
                      task_ids=ids, task_range=None, optimize=optimize, memory_mode=mode,
                      optimization_rounds=int(os.environ['OPTIMIZATION_ROUNDS']),
                      memory_dir=str(batch / 'memory' / name),
                      memory_snapshot_dir=None, memory_snapshot_label=None,
                      memory_record_generation_traces=True, starting_kernel_root=None)
        config.update(fair_comparison=fair, llm_policy=POLICY_VERSION if calibrated else 'legacy', response_cache_dir=(
            str(batch / 'response_cache' / f'r{repeat:02d}') if fair else None))
        RunnerConfig(**config).validate()
        if baseline and arm == 'o_minus_m_minus':
            # Preserve evaluator/generation budgets and task order across arms.
            matching = ('kernelbench_path', 'model', 'api_base_url', 'api_key_env',
                        'random_seed', 'candidate_count', 'search_budget', 'beam_width',
                        'cpu_worker_limit', 'num_correct_trials', 'benchmark_warmup_ms',
                        'benchmark_rep_ms', 'correctness_allow_tf32',
                        'generation_project_contract', 'generation_timeout_s',
                        'fair_comparison',
                        'llm_timeout_s', 'agent_test_timeout_s', 'evaluation_timeout_s',
                        'gpu_arch')
            defaults = RunnerConfig().public_dict()
            for key in matching:
                if baseline_config.get(key, defaults.get(key)) != config.get(key, defaults.get(key)):
                    raise SystemExit(f'Reused baseline differs in {key}')
            if (baseline_config.get('optimize') or baseline_config.get('memory_mode') != 'off'
                    or baseline_config.get('selected_task_ids') != ids
                    or baseline_config.get('starting_kernel_root')):
                raise SystemExit('Baseline must be a full matching O-M- run without seed reuse')
            plan['runs'].append({'name': name, 'reused_run': str(baseline),
                                 'gpu_id': baseline_config['gpu_id'],
                                 'optimize': False, 'memory_mode': 'off',
                                 'seed': config['random_seed']})
            print(f'{name}: reuse {baseline} (may still be running)')
            continue
        path = batch / 'configs' / f'{name}.json'
        plan['runs'].append({'name': name, 'config': str(path), 'optimize': optimize,
                             'memory_mode': mode, 'seed': config['random_seed'],
                             'gpu_id': config['gpu_id']})
        print(f'{name}: {len(ids)} tasks, optimize={optimize}, memory={mode}, '
              f'seed={config["random_seed"]}, gpu={config["gpu_id"]}, '
              f'optimization_rounds={config["optimization_rounds"]}, '
              f'fair_comparison={config["fair_comparison"]}, llm_policy={config["llm_policy"]}')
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
if (( RESUME_PENDING )); then
  [[ -f "$BATCH_DIR/plan.json" && ! -e "$BATCH_DIR/experiments" ]] || {
    echo 'Resume requires a prepared batch with no started arms' >&2; exit 2;
  }
  rm -f "$BATCH_DIR/exit_code"
else
  [[ ! -e "$BATCH_DIR/plan.json" ]] || { echo 'Batch already prepared; use a new BATCH_NAME' >&2; exit 2; }
fi
trap 'code=$?; echo "$code" >"$BATCH_DIR/exit_code"' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if (( ! RESUME_PENDING )); then prepare_plan; fi

# Reject an unavailable optimization factor, including NCU permission failures.
# Checking ncu --version alone would miss ERR_NVGPUCTRPERM.
command -v nvidia-smi >/dev/null
command -v ncu >/dev/null
check_idle() {
  "$PY" -u scripts/wait_for_idle_gpu.py --gpu "$GPU_ID" \
    --timeout-s "$GPU_WAIT_SECONDS" --confirmations "${1:-4}"
}
cat >"$BATCH_DIR/ncu_probe.py" <<'PY'
import torch, triton
assert torch.cuda.is_available(), 'CUDA unavailable'
x = torch.randn(256, 256, device='cuda')
y = x @ x
torch.cuda.synchronize()
print('Torch', torch.__version__, 'Triton', triton.__version__)
PY
if [[ -n "$GPU_POOL" ]]; then
  "$PY" -u scripts/schedule_l1_available.py --batch "$BATCH_DIR" --gpu-pool "$GPU_POOL"
  exit $?
fi
preflight_gpu() {
  # Avoid running the probe on an occupied card; the full quiet window is
  # checked immediately before launching the real arm, after the probe exits.
  check_idle 1
  CUDA_VISIBLE_DEVICES="$GPU_ID" ncu --set basic --target-processes all \
    "$PY" "$BATCH_DIR/ncu_probe.py" >"$BATCH_DIR/ncu_preflight_gpu${GPU_ID}.log" 2>&1 || {
      echo "NCU preflight failed on GPU $GPU_ID" >&2; exit 1;
    }
  if rg -q 'ERR_|No kernels were profiled' "$BATCH_DIR/ncu_preflight_gpu${GPU_ID}.log"; then
    echo "NCU did not profile successfully on GPU $GPU_ID" >&2
    exit 1
  fi
}
if [[ -z "$GPU_IDS" ]]; then
  preflight_gpu
fi

run_arm() {
    local arm="$1" name
    if [[ -n "$GPU_IDS" ]]; then
      preflight_gpu
    fi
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
}
for ((repeat=1; repeat<=REPEATS; repeat++)); do
  arm_index=0
  arm_pids=()
  for arm in o_minus_m_minus o_minus_m_plus o_plus_m_minus o_plus_m_plus; do
    if [[ -n "$BASELINE_RUN" && "$arm" == o_minus_m_minus ]]; then
      echo "Reusing existing baseline: $BASELINE_RUN"
      continue
    fi
    if [[ -n "$GPU_IDS" ]]; then
      GPU_ID="${ARM_GPUS[$arm_index]}"
      run_arm "$arm" &
      arm_pids+=("$!")
      arm_index=$((arm_index + 1))
    else
      run_arm "$arm"
    fi
  done
  failed=0
  for arm_pid in "${arm_pids[@]}"; do
    if ! wait "$arm_pid"; then failed=1; fi
  done
  (( failed == 0 )) || { echo 'One or more arms stopped; inspect health reports' >&2; exit 1; }
done
"$PY" -m kernelbench_runner.memory_cli inspect-runs \
  --output-root "$BATCH_DIR/experiments" --output "$BATCH_DIR/coverage.json" \
  >"$BATCH_DIR/coverage.log" 2>&1
echo "Scheduled arms complete: $BATCH_DIR (inspect per-task statuses and any reused baseline separately)"
