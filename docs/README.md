# Working in this repo on the A30 server

Operational guide for running the KernelBench L1 runner here. Read this before
running anything. It records the interpreter, server configuration, exact
commands, and the mistakes that waste the most time.

Related docs:
- `docs/KERNELBENCH_L1.md` — evaluation protocol and task semantics.
- `docs/KERNELAGENT_ARCHITECTURE.md` — generation pipeline overview.
- `docs/MEMORY_INTEGRATION_NOTES.md` — cross-task memory schema, anti-leakage
  rules, status (implemented vs planned), and hook points.
- `docs/A30_SERVER_RUNBOOK.md` — the Docker-based runbook (do **not** use it on
  this host; see "Hard rules").

## Quick facts

| Item | Value |
| --- | --- |
| Git root / repo root | `/data/root/work/KernelAgent` |
| KernelBench dataset | `/data/root/work/KernelBench` (tasks in `KernelBench/level1/`) |
| Python interpreter | `/data/root/venvs/kernelagent/bin/python3.10` |
| Python / Torch / Triton | 3.10.12 / `2.9.1+cu126` / `3.5.1` |
| GPUs | 4 × NVIDIA A30 (compute cap 8.0), driver 535.86.10, CUDA 12.2 |
| GPUs allowed by the runner | `--gpu-id 0`, `1`, `2` or `3` (mapped to `CUDA_VISIBLE_DEVICES`) |

There is **no activated virtualenv by default** in a fresh shell. `python3.10`
resolves to `/usr/bin/python3.10` (no torch/triton). Always call the venv
interpreter by absolute path, or activate it first:

```bash
source /data/root/venvs/kernelagent/bin/activate
# or, preferred for scripts:
PY=/data/root/venvs/kernelagent/bin/python3.10
```

## Server configuration (model / endpoint / key)

The server runs the DeepSeek-compatible endpoint. Effective values:

| Setting | Value |
| --- | --- |
| `model` | `deepseek-flash` |
| `api_base_url` | `https://api.deepseek.com` |
| `api_key_env` | `DEEPSEEK_API_KEY` |

The key value lives in the untracked `.env` at the repo root and is loaded by
`kernelbench_runner` at startup; the runner copies it into `OPENAI_API_KEY` for
the KernelAgent provider. **Never print, echo, or write the key value** (it will
otherwise end up in logs/artifacts). The tracked example
`configs/kernelbench_l1.example.json` uses a different model and must not be
edited; use a temporary config or CLI overrides instead.

Note: DeepSeek thinking consumes the same output-token budget as answer content.
The v10 fair launcher retains `llm_policy=phase-v1`: code generation/optimization use
64K tokens and low effort, while analysis/reflexion disable thinking. The API's
393216-token maximum is separate from these experimental budgets. See
[phase calibration](deepseek_phase_calibration.md) for deadlines and verification.

## Preflight checks

```bash
cd /data/root/work/KernelAgent
PY=/data/root/venvs/kernelagent/bin/python3.10

# interpreter + CUDA
$PY -c "import torch,triton;print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), triton.__version__)"

# KernelBench task files exist
ls /data/root/work/KernelBench/KernelBench/level1 | head

# GPU state; only run when the target GPU is idle (memory ~21MiB, util 0%)
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
```

## Run a smoke test (the supported path)

`kernelbench_runner` is the only supported entry point. It generates kernels via
KernelAgent and evaluates them with `kernelbench_runner.evaluate_one`; it does
**not** use KernelBench's `eval.py` or any eval-only harness.

1. Create a temporary config (server settings; keep it out of git). Example at
   `/tmp/opencode/kernelbench_l1.deepseek.json`:

   ```json
   {
     "kernelbench_path": "/data/root/work/KernelBench",
     "output_root": "/data/root/work/KernelAgent/runs",
     "model": "deepseek-flash",
     "api_base_url": "https://api.deepseek.com",
     "api_key_env": "DEEPSEEK_API_KEY",
     "gpu_id": 0,
     "gpu_arch": ["Ampere"],
     "cpu_worker_limit": 4,
     "candidate_count": 4,
     "search_budget": 5,
     "beam_width": 2,
     "random_seed": 42,
     "num_correct_trials": 5,
     "benchmark_warmup_ms": 1000,
     "benchmark_rep_ms": 100,
     "generation_timeout_s": 1800,
     "llm_timeout_s": 1200,
     "agent_test_timeout_s": 300,
     "evaluation_timeout_s": 300
   }
   ```

2. Clean only the repo-root `runs/` (verify the path first):

   ```bash
   GROOT=$(git rev-parse --show-toplevel)      # /data/root/work/KernelAgent
   rm -rf "$GROOT/runs" && mkdir -p "$GROOT/runs"
   ```

3. Launch from the repo root with a **unique** experiment name. Pass multiple
   `--task-id` (never `--all`). Use `setsid` so the run survives shell/tool
   timeouts:

   ```bash
   EXP="l1_smoke_$(date -u +%Y%m%dT%H%M%SZ)"
   LOG="/tmp/opencode/${EXP}.log"
   cd /data/root/work/KernelAgent
   setsid /data/root/venvs/kernelagent/bin/python3.10 -m kernelbench_runner.cli \
     --config /tmp/opencode/kernelbench_l1.deepseek.json \
     --experiment-name "$EXP" \
     --kernelbench-path /data/root/work/KernelBench \
     --gpu-id 0 \
     --seed 42 --num-correct-trials 5 \
     --benchmark-warmup-ms 1000 --benchmark-rep-ms 100 \
     --task-id 1 --task-id 40 --task-id 88 --task-id 50 --task-id 95 \
     >"$LOG" 2>&1 </dev/null &
   ```

   If the shell that launched it is killed, the run keeps going because it is in
   its own session. Do not run the launcher through a foreground wait that can
   be timed out.

4. Monitor progress (results are written only after each task completes):

   ```bash
   EXP=$(ls -1t /data/root/work/KernelAgent/runs | head -1)
   ls  /data/root/work/KernelAgent/runs/$EXP/kernels
   wc -l /data/root/work/KernelAgent/runs/$EXP/task_results.jsonl
   pgrep -af kernelbench_runner.cli
   ```

## Outputs

Everything lands under `runs/<experiment_name>/`:

- `config.json` — resolved configuration plus the evaluation/benchmark policy;
  includes a `memory` block (mode, directories, and the retrieval memory version
  at run start) when memory is enabled.
- `task_results.jsonl` — one schema-v2 record per task. When memory is enabled
  each record's `metadata.memory` reports the memory version actually used, the
  number of attempt/retrieval records ingested, and the mode.
- `kernels/<NNN_task>/` — `kernel_function.py`, `ModelNew.py`,
  `task_result.json`, `kernelagent_result.json`,
  `kernelagent_benchmark_result.json`; with memory on also
  `memory_config.json`, and (with `--optimize`) `optimization_result.json`,
  `kernel_function_optimized.py`.
- `logs/<NNN_task>/` — `kernelagent.log`, `kernelagent_benchmark.log`; with
  memory + `--optimize`, `optimization/optimization_attempts.jsonl` and
  `optimization/optimization_retrievals.jsonl`.
- `runner_console.log` — copy of the launcher stdout if you saved it.
- Memory store (when enabled, default `memory/`) — `task_results.jsonl`,
  `attempts.jsonl`, `summaries.jsonl`, `retrieval_log.jsonl`.

Per-task `evaluation_status` is one of `passed`, `generation_failed`,
`generation_timeout`, `adapter_failed`, `compile_failed`, `runtime_failed`,
`oom`, `incorrect`, `timing_failed`, `evaluation_failed`, `evaluation_timeout`.
`speedup = torch.compile(reference) / candidate`. `oom` is a non-evaluable
status (correctness/benchmark ran out of GPU memory); exclude it from speedup
aggregates instead of counting it as incorrect. Memory-heavy L1 tasks
(e.g. 19–32, 38–39 with ~6–8 GiB input tensors) may OOM on a 24 GiB A30.

For the smoke set the expected shape is: simple elementwise/reduction tasks pass
(e.g. tasks 1, 88, 95); harder tasks (40 LayerNorm, 50 Conv2d 11×11 s4 p2) only
pass once the `deepseek-flash` token budget fix is in place. `speedup < 1` is
normal here because the baseline is `torch.compile` and the generated kernels are
correctness-oriented, not tuned.

**Baseline scope:** the current 5-task run (`runs/l1_smoke_*`, `runs/l1_verify_*`)
is for **engineering flow validation only**. A full L1 baseline and any
memory-benefit evaluation are deferred and are not prerequisites for the memory
implementation.

## Optional optimization stage (`--optimize`) — currently OFF and blocked

`kernelbench_runner` can run KernelAgent's hardware-guided `OptimizationManager`
on a generated kernel before evaluation. It is **off by default**. Enable with
`--optimize` plus `--optimization-strategy greedy|beam_search`,
`--optimization-rounds`, etc.

It cannot run in this container: `OptimizationManager` requires NVIDIA Nsight
Compute (`ncu`), which needs GPU performance-counter access. NCU 2023.2.2 is
installed, but profiling fails with `ERR_NVGPUCTRPERM` because the container
lacks `CAP_SYS_ADMIN` / `nvidia-caps` device access and the host driver has
`RmProfilingAdminOnly=1`. This must be fixed on the host
(`--cap-add SYS_ADMIN` + `/dev/nvidia-caps`, or
`NVreg_RestrictProfilingToAdminUsers=0`). Until then `--optimize` degrades to a
no-op and the original kernel is used.

New memory treatment: [quality-v4 source-grounded memory and semantic gates](memory_semantics_v4.md),
built on [quality-v3 state-conditioned retrieval](memory_state_v3.md),
built on [quality-v2 evidence enrichment](memory_quality_v2.md).
It preserves valid M− controls and restarts only M+ arms from independent empty
stores after CPU and real-GPU evidence checks.

## Cross-task memory (`--memory-mode`) — implemented, default OFF

`kernel_memory/` stores versioned, local, newline-delimited JSON experience.
It is **off by default**; `--memory-mode off` (the default) preserves the
previous behavior exactly.

| Mode | Retrieval | Writes |
| --- | --- | --- |
| `off` (default) | none | none |
| `collect` | none | task results + attempt evidence |
| `frozen` | frozen snapshot only | this run's evidence (separate dir) |
| `continual` | store at task start | append after each task |

Flags: `--memory-mode`, `--memory-dir`, `--memory-snapshot-dir`,
`--memory-max-items`, `--memory-prompt-budget-chars`,
`--memory-include-failures`, `--memory-allow-foreign-compat`,
`--memory-record-generation-traces`.

Offline, CPU-only tooling (never starts GPU work or model calls):

```bash
PY=/data/root/venvs/kernelagent/bin/python3.10
# Explicit coverage report for existing runs (missing data is marked, not inferred)
$PY -m kernelbench_runner.memory_cli inspect-runs --output-root runs
# Audit a memory store
$PY -m kernelbench_runner.memory_cli report --store memory
# Offline, rule-based strategy-summary construction
$PY -m kernelbench_runner.memory_cli summarize --store memory
# Freeze a snapshot for a frozen-memory experiment
$PY -m kernelbench_runner.memory_cli snapshot --store memory \
  --dest memory_snapshots/source_v1 --label source_v1
```

Retrieval is wired into **both** prompt-construction sites: seed generation
(before any seed exists, using only source-derived features with
`bottleneck=unknown`) and the optimization stage (after the bottleneck
diagnosis). It is therefore active even with `--optimize` off, which is what
makes the memory factor independent of `optimize`. Static RAG examples and
measured memory are rendered as separate prompt blocks. When NCU is
unavailable, generation-arm memory carries internal-test evidence only (no
parent-relative performance or profile); see `docs/MEMORY_INTEGRATION_NOTES.md`.

Control configs (no secrets; set `model`/`api_*` for your server). The
`O+` rows need NCU; the `O-` row runs without it:

| Arm | Config | optimize | memory |
| --- | --- | --- | --- |
| O- M- | `configs/memory_gen_off.json` | off | off |
| O- M+ | `configs/memory_gen_frozen.json` | off | frozen (generation retrieval) |
| O+ M- | `configs/memory_control_off.json` | on | off |
| O+ M+ | `configs/memory_frozen_unseen_eval.json` | on | frozen |
| source | `configs/memory_source_collect.json` | on | collect |
| reuse | `configs/memory_continual_retest.json` | on | continual |

Frozen arms read `memory_snapshots/source_v1`, built from the source config via
`memory_cli snapshot`. These configs are templates; running them is a separate,
explicitly-started GPU experiment. See `docs/MEMORY_INTEGRATION_NOTES.md` for the
schema, anti-leakage rules, and what is implemented versus planned.

### Full L1 continual-memory 2x2 (cross-task self-evolution)

For the end-to-end cross-task agent experiment, use **continual** memory.
Each task reads the store available at task start; after completion the runner
appends task results and attempt evidence, which subsequent tasks can retrieve.
Generation traces are enabled so the generation-only arm also collects evidence.
Strategy-summary construction is still an offline operation; continual mode does
not automatically rebuild summaries after every task.

| Arm | Hardware-guided optimization | Memory |
| --- | --- | --- |
| O- M- | off | off |
| O- M+ | off | continual |
| O+ M- | on | off |
| O+ M+ | on | continual |

`scripts/run_l1_2x2_continual.sh` runs **all locally available numbered L1
tasks**, in ascending task-ID order, in every arm. No source/eval split or frozen
snapshot is used. Each arm and repeat has its own initially empty memory store;
experience never flows between arms or repeats. Starting kernels are generated
independently, allowing continual memory to influence both generation and
optimization. These are unpaired end-to-end runs, including the O+ arms.

```bash
cd /data/root/work/KernelAgent
# Validate configs and print full task coverage; no model/GPU calls or artifacts.
bash scripts/run_l1_2x2_continual.sh --dry-run
# Default: one repeat, three optimization rounds, V10 fair protocol.
# All four arms run serially on GPU 0, detached with setsid.
bash scripts/run_l1_2x2_continual.sh
# Optional overrides; --foreground is intended for a scheduler/managed shell.
GPU_ID=1 REPEATS=3 SEED=42 BATCH_NAME=l1_continual_trial \
  bash scripts/run_l1_2x2_continual.sh
```

Environment overrides: `PY`, `KERNELBENCH_PATH`, `GPU_ID` (0–3), `GPU_IDS`, `REPEATS`,
`OPTIMIZATION_ROUNDS`, `BASELINE_RUN`, `GPU_WAIT_SECONDS`, `SEED`, `MODEL`, `API_BASE_URL`,
`API_KEY_ENV`, `BATCH_NAME`, `FAIR_COMPARISON`. Defaults use the
venv interpreter and DeepSeek server settings above. Key values stay in `.env`
or the environment; generated configs contain only the key variable name.
The evaluator seed is shared across arms within each repeat and incremented
between repeats; this does **not** seed LLM sampling. Use `REPEATS >= 3` for
comparisons of these independently generated kernels.

The initial full-coverage run defaults to `REPEATS=1`,
`OPTIMIZATION_ROUNDS=3`, and `FAIR_COMPARISON=1`, using
`replay-ordered-fp32-ieee-v10` and DeepSeek `phase-v1`. Four arms cover all
100 tasks, for 400 task executions. Candidate count and correctness trials
remain unchanged. This gives an initial trajectory and does not establish
repeatable statistical benefit. Dry-run output prints the resolved protocol,
repeat count, rounds, and each arm’s fairness and LLM-policy settings.

Legacy baseline reuse requires explicitly opting out with `FAIR_COMPARISON=0`;
it is not allowed for the fresh V10 comparison. An existing O- M- run can be
retained (including while it is still running) by
setting `BASELINE_RUN` to its `experiments/r01_o_minus_m_minus` directory:

```bash
FAIR_COMPARISON=0 GPU_ID=1 REPEATS=1 OPTIMIZATION_ROUNDS=3 \
  BASELINE_RUN=/absolute/path/to/existing/experiments/r01_o_minus_m_minus \
  bash scripts/run_l1_2x2_continual.sh
```

This launches only the remaining three arms with fresh memory stores and records
the baseline reference in `plan.json`. It checks that task selection, seed,
generation and evaluation settings match the baseline. First cancel scheduling
by the old launcher **without stopping its baseline monitor/runner**, so the old
three-repeat workflow cannot launch unwanted arms later. Monitor the retained
baseline separately; the new batch's exit status and coverage report describe
only its three newly scheduled arms. When using a second GPU, retain the device
IDs in reporting; GPU-to-GPU differences can affect measured performance.

To restart all four arms from scratch on the four A30 cards:

```bash
GPU_IDS=0,1,2,3 REPEATS=1 OPTIMIZATION_ROUNDS=3 \
  bash scripts/run_l1_2x2_continual.sh
```

To assign queued whole arms when GPUs become available, use
`GPU_POOL=3,0,1,2 bash scripts/run_l1_2x2_continual.sh` (leave `GPU_IDS` unset).
Running arms stay on their assigned GPU. The scheduler checks immediate
availability once before NCU, then requires four consecutive quiet samples
60 seconds apart after NCU; it does not wait through two quiet windows.
Assignments are recorded in `scheduler_events.jsonl` and resolved configs.

GPU IDs are assigned in arm order: O- M-, O- M+, O+ M-, O+ M+.
The four arms run concurrently, with 100 tasks processed sequentially inside
each arm. This mode requires four distinct IDs, one repeat, and no reused
baseline. Each arm checks/profiles its own GPU independently and keeps its configs,
logs and memory isolated. All arms retain the same seed, task order, candidate
count and correctness budget; record the GPU assignment when reporting results.
If a card is occupied, its arm waits up to `GPU_WAIT_SECONDS` (default 600)
without blocking other arms. For a shared server, set e.g.
`GPU_WAIT_SECONDS=86400` to allow up to a day for a selected card to become idle.
Before launching an arm, `scripts/wait_for_idle_gpu.py` requires four consecutive
samples at 60-second intervals, spanning at least three minutes. Each sample
must report zero utilization, at most 512 MiB of memory, and no compute PIDs
(including PIDs whose names are hidden by a container). Activity or a failed
query resets the streak. This tolerates small driver allocations while rejecting
resident jobs, even when their instantaneous utilization is zero. Sampling does
not prove inactivity between samples or reserve the GPU against future jobs.
The NCU probe uses a single quiet sample; the full window is checked after it
exits and before the actual experiment starts.

The workflow checks that the selected GPU is idle before each arm and runs a
real NCU profiling probe before any model calls. If NCU is absent or counters
are inaccessible, it stops: a no-op optimization stage cannot represent O+.
The probe itself starts a small GPU workload. The current container limitation
described above must be resolved before the full 2x2 can run. GPU idle checks
are not a scheduler reservation; reserve the selected GPU for the experiment.

Artifacts are isolated under `runs/<BATCH_NAME>/`:

- `plan.json`, `configs/` — task order and resolved per-arm configs.
- `experiments/rNN_<arm>/` — ordinary runner outputs and per-task results.
- `memory/rNN_<arm>/` — separate continual stores for M+ arms.
- `launcher.log`, `launcher.pid`, `<run>.log`, `ncu_preflight.log` — execution logs.
- `<run>_memory_report.json`, `coverage.json` — memory and artifact audit reports.
- `exit_code` — written on workflow exit; `0` means orchestration completed,
  not that all tasks passed. A missing file means running or abruptly terminated.

Existing outputs are never deleted; use a new batch name for a new launch.
Each arm is supervised by `scripts/monitor_l1_run.py`, which audits completed
task results and generation logs every 60 seconds and writes `<run>_health.json`. Recognized API or
dependency failures, memory ingestion errors, invalid passed-task timings,
mock fallbacks, optimizer errors, task-order mismatches, or three consecutive generation
failures stop the current runner process group and the batch. Ordinary kernel
incorrectness and OOM remain recorded outcomes. A stopped batch requires log
inspection and a new batch after repair; the monitor does not patch code or
automatically retry invalid experiments.
Monitor the printed launcher log and the per-arm `task_results.jsonl` files.
Compare correctness, per-task speedup and geomean over comparable evaluable
tasks (exclude OOM), plus memory versions/retrieval evidence and prompt-token
cost where recorded. Examine performance by task position as experience grows;
task-ID order can affect the result. This protocol measures online learning
over the full trajectory, rather than transfer from a fixed source snapshot.

For a full batch with its predefined `task_type_manifest.json`, run the offline
analysis (it can also produce explicitly partial reports during execution):

```bash
python -m scripts.analyze_l1_full --batch runs/<BATCH_NAME>
```

`full_analysis.json` and `full_analysis.md` retain all task statuses, report the
four-arm common valid performance population, and compare M+/M- separately at
each optimization setting. They include fixed 20-position bins, predefined
operator groups, retrieval provenance, phase token usage and replay counts.
Actual API costs exclude inherited usage from response replay. Assigned GPU
elapsed time includes API waits and CPU work; it is not active kernel time.
One repeat and fixed task order support descriptive comparisons, not causal
learning claims or statistical significance.

Full V10 found a benchmark allocation issue on original-shape tasks 38, 39 and
87: all five correctness trials pass, but Triton's 256 MiB flush buffer can
split a freed 8 GiB output allocation after warmup, leaving an unusable 7.75 GiB
remainder. Isolated baseline replays reproduce OOM with the original order and
pass when the same flush buffer is allocated before warmup. See
[the allocator investigation](full_v10_allocator_investigation.md).
`kernelbench_runner.evaluate_one --benchmark-cache-policy preallocate` is an
explicit supplemental measurement option that keeps the normal Triton buffer
alive across the alternating timing pairs. Its default is `legacy`, preserving
the current full batch. Use a separate supplemental batch and saved original
candidates; retain original results and do not reroll failed candidates. A
supplement on a saved M+ trajectory does not establish what its later memory
would have contained under corrected measurements.
The subsequent optimizer-path failure and repaired continuation batch are also
documented in that investigation. Repair configs explicitly select
`benchmark_cache_policy=preallocate`; `resume_prefix_dir` can reuse a reviewed
contiguous prefix in a fresh run directory. A continual-memory continuation
requires an exact historical memory-version match, not the final store.

### Controlled candidate replay and FP32 precision (opt-in)

The completed V10 pilot is documented in [the V10 diagnostic report](diagnostic_v10_report.md).
All four arms passed 16/16 tasks. Their geometric-mean speedups were 1.047x,
1.074x, 1.356x, and 1.485x (O−/M−, O−/M+, O+/M−, O+/M+). All 383 actual
API requests completed without errors or empty replies. This batch ran serially
on GPU 3 (`PILOT_SERIAL_GPU=3`), with fresh continual memory in each M+ arm.
A single repeat does not establish stable memory gains; attention remains below
the compiled reference. No full run was started.

The completed v7 pilot and its fixes are documented in
[the diagnostic report](diagnostic_v7_report.md). All four arms finished 16 tasks;
on the same 15 passing tasks their geometric-mean speedups were 1.028x, 1.170x,
1.530x, and 1.563x (M−O−, M+O−, M−O+, M+O+). Keep the failed attention task in
success-rate reporting. This single-repeat pilot does not establish a stable
memory benefit; review empty reasoning-only replies and request latency before
scaling up. No full run was started.

For a diagnostic run before committing to full L1, use:

```bash
bash scripts/run_l1_2x2_pilot.sh --dry-run
bash scripts/run_l1_2x2_pilot.sh
```

This fixes the v10 fair protocol, one repeat, three optimization rounds, and four
separate GPUs, for 16 tasks x 4 arms = 64 executions. It creates fresh memory
and a new per-batch response cache. The fixed IDs are:

| IDs | Coverage |
| --- | --- |
| 1, 5 | GEMM and elementwise scaling |
| 40, 42 | LayerNorm and 2D max pooling |
| 47, 49 | Sum and max reduction |
| 63, 64 | Standard Conv2d and transposed Conv1d |
| 82, 83 | Related depthwise convolutions for transfer diagnosis |
| 88, 89 | GELU and cumulative scan |
| 95, 97, 98, 99 | Cross entropy, attention, KL divergence, triplet loss |

Tasks retain their original shapes and execute in ascending ID order in each
arm. Large-tensor cases deliberately exercise memory handling; do not silently
shrink them or count OOM as incorrect. Fair-mode reference benchmarks release
their unused CUDA allocator cache before launching isolated candidate work.
The full launcher also accepts optional `TASK_IDS=1,40,...`; without it, all L1
tasks are selected. Inspect the pilot's per-arm health, precision metadata,
source hashes, retrieval logs and optimization gains before launching full L1.
Protocol `replay-ordered-fp32-ieee-v3` uses the same seeded project correctness
contract for generation and optimizer verification. Output comparison runs on
CPU, avoiding GPU `allclose` temporaries on large tasks; the optimizer honors
`agent_test_timeout_s` instead of silently using its 30-second default.
Verification failures retain the full error and classify OOM/timeout separately.
`metadata.optimization_stage` distinguishes a completed optimization treatment
from a correct fallback kernel; fallback results are excluded from optimization
effect comparisons. Fair runners persist the failed task then stop immediately,
without starting the next task during the monitor's 60-second polling interval.
Memory retrieval gives no bottleneck bonus for `unknown`, labels generation-only
evidence as correctness-only, and excludes regressions when failures are disabled.
Protocol v4 also registers the verified initial kernel with its measured latency
before search. A rejected/truncated mutation retains that incumbent as a valid
completed no-gain outcome, with failed-attempt evidence preserved, rather than
turning its time into infinity. Nonfinite initial benchmark times still stop the
arm. `round_outcomes` and `selected_program_id` expose this distinction.
Fair final evaluation alternates reference/candidate timing order for three
samples each and reports the median latency of each side. All six raw samples
are retained in `benchmark_sampling`; this reduces sensitivity to a single
transient baseline slowdown without choosing the fastest result. It does not
replace independent experiment repeats or GPU rotation for a full study.
Protocol v5 binds optimizer timing and NCU invocation to the project contract:
only required positional model state is forwarded, never constructor scalars
or parameters guessed by name. The timing execution probe releases its output
before measurements, and NCU warmups do not retain previous outputs. This fixes
task 49 signature mismatches and task 63's retained 8-GiB output OOM.
Legacy provider clients honor `llm_timeout_s` with a 30-second connection window
and the SDK's bounded retries; phase-v1 uses the shorter per-phase total deadlines below. Provider failures retain their cause,
stop without route/mock fallback, and are recorded as infrastructure errors;
ordinary incorrect candidates still follow the fixed search budget.
The local v6 pilot inherits the shell's domain-specific proxy bypass. On this
server, `/root/.bashrc` includes `api.deepseek.com`, `deepseek.com` and
`.deepseek.com` in both `NO_PROXY` and `no_proxy`, preserving other proxy rules.
Source the file in an existing interactive terminal to activate the change.
`plan.json` records the API hostname and whether its environment proxy is bypassed.
Legacy clients use five SDK retries. The v10 DeepSeek phase policy allows one
transport retry within the same total request deadline; it never retries based
on response quality. Both direct and proxied long-request probes succeeded
in the v5 audit, so the intermittent connection failure is not attributed solely
to the proxy. Full failed-worker error chains/tracebacks are retained per round.
Protocol v10 applies the FP32/IEEE policy inside fresh verification test
interpreters, including generated subgraph tests. The v9 diagnostic exposed a
TF32 reference mismatch in this path; see the
[precision repair report](diagnostic_v9_precision_repair.md). A fresh four-arm
batch is required after this fix.

Protocol v9 also selects the complete `kernel_function` code block when an LLM
response places an analysis snippet before the full implementation. This applies
to seed generation, optimization, and refinement even with only one test file.
The v8 diagnostic was stopped after an attention refinement exposed this parser
error; its artifacts remain preserved and must not be mixed into v9 comparisons.
See [the parser repair report](diagnostic_v8_parser_repair.md).

Protocol v8 added phase budgets, explicit thinking settings, cancellable HTTP
request deadlines, request telemetry, and applicability-gated memory retrieval.
The per-arm `llm_request_events.jsonl` records actual requests' phase, budget,
finish_reason, elapsed time, response ID and usage, or typed failure. Cache hits
remain marked in `llm_response_cache_events.jsonl`; their elapsed/usage values
refer to the original request. `plan.json` snapshots all phase profiles. No
credentials, prompts or raw reasoning are included in request telemetry.

Protocol v7 records empty/incomplete optimization generations as failed attempts
before the next round, so feedback changes subsequent prompts instead of replaying
the same empty response. Replayed empty responses remain failed samples, never
silently replaced by extra sampling. Workers export only newly observed attempts
and reflexions; inherited history stays available as prompt context and is not
counted again as cross-task evidence. Memory preserves manager-global rounds,
worker IDs and local-round provenance, and nonfinite timings carry no measurement
credit. A completed no-gain search remains distinct from an infrastructure failure.
Use fresh stores/cache; do not pool results across protocol versions.

After completion or an early stop, generate an offline summary with:

```bash
python scripts/analyze_l1_diagnostic.py --batch runs/<batch-name>
```

The report writes `diagnostic_analysis.json` and `.md`, excludes failed optimizer
fallbacks, and compares only the intersection of valid task IDs across arms.

The pilot does not automatically launch a full experiment after completion:
successful orchestration alone does not establish optimization benefit.

Explicit legacy runs (`FAIR_COMPARISON=0`) use independent LLM samples and choose the first
candidate to finish verification. Even the first task, with empty memory, can
therefore produce very different kernels and speedups. Those differences cannot
be attributed to memory. Use the following protocol for a new controlled run:

```bash
FAIR_COMPARISON=1 GPU_IDS=0,1,2,3 REPEATS=1 OPTIMIZATION_ROUNDS=3 \
  bash scripts/run_l1_2x2_continual.sh
```

This mode implements two controls:

- **Replay and ordered selection.** All four arms share a response cache at
  `runs/<batch>/response_cache/r01/`. The key includes the endpoint, provider,
  model, full messages and sampling/token parameters. A complete batch of four
  independently sampled responses is cached together under a process lock;
  concurrent requests reuse that ordered batch rather than collapsing all four
  candidates into one response. Changed memory context produces a different
  request and fresh responses. Candidates are verified/refined sequentially in
  index order, selecting the lowest-index candidate that passes within its
  budget, rather than the first worker to finish. This may increase wall time
  if earlier candidates fail. Identical prompts are controlled; different
  feedback, profile measurements or memory prompts can still diverge.
- **FP32/IEEE dot contract.** Every request includes the same precision
  instruction. The candidate source gate rejects FP16/BF16/FP8/FP64 casts/types,
  explicit non-IEEE or dynamically selected dot precision, precision-default
  overrides, and inline assembly/scaled-dot shortcuts. The runtime pins
  `TRITON_F32_DEFAULT=ieee` and disables PyTorch TF32 in contract tests and final
  evaluation. Generation verification, optimization correctness tests, final
  generated source and final evaluation all apply the gate. This is a source
  contract for ordinary generated Python/Triton, not a proof of arbitrary
  dynamically constructed code's numeric behavior. Output dtype/tolerance tests
  remain required.

Protocol `replay-ordered-fp32-ieee-v2` additionally pins the optimizer's eager and
compiled reference inputs/models, isolated candidate benchmark inputs, model
initialization tensors and NCU profiling wrappers to FP32. Reference timing
previously defaulted to BF16 inside the optimizer despite FP32 final evaluation;
v1 runs must not be mixed with v2 runs. The legacy non-fair mode is unchanged.
Optimization results now include `kernel_changed`,
`optimizer_speedup_vs_initial`, `runtime_improved` and source hashes.
`optimized=true` remains a compatibility field meaning the stage returned a
kernel; it does not mean a faster kernel was found. Internal speedup is
initial/best optimizer timing, whereas task-result `speedup` is
`torch.compile`/final candidate under the independent final evaluator. Small
internal timing gains are not evidence of statistical significance.

Each independent repeat uses a separate cache directory. Never share a cache
between repeats when estimating variance. Cache files contain response content,
usage and hashes, not API keys or request prompts. Per-arm
`llm_response_cache_events.jsonl` records cache hits, original token usage and
actual API-call counts; cached original token usage is not a new billed call.
Config fields `fair_comparison` / `response_cache_dir` and plan field
`fairness_protocol` record the protocol. CLI equivalents are `--fair-comparison`
and `--response-cache-dir`; use the same directory across arms of one replicate.
The replay-enabled OpenAI-compatible provider is required for this protocol.

The default is off. Enabling it requires a fresh batch; existing legacy baseline
reuse is disallowed. Running batches retain their recorded legacy settings and
are not retroactively changed. A single controlled repeat remains exploratory:
independent repeats and GPU rotation are still needed to assess robust benefit.

### Frozen-memory 2x2 (held-out transfer ablation)

The factors are `O` = hardware-guided optimization (`--optimize`, needs NCU) and
`M` = measured cross-task memory (`--memory-mode`). The eval tasks must be
**disjoint** from the memory source tasks (the committed configs use source
`[2,36,63,94,98]` and eval `[1,40,88]`).

```bash
PY=/data/root/venvs/kernelagent/bin/python3.10
# Server settings are not in the tracked configs; pass them on the CLI or use a
# temp config: --model deepseek-flash --api-base-url https://api.deepseek.com \
#   --api-key-env DEEPSEEK_API_KEY
COMMON="--model deepseek-flash --api-base-url https://api.deepseek.com --api-key-env DEEPSEEK_API_KEY --gpu-id 0"

# 1) Build source memory (source tasks, optimize on, collect only)
$PY -m kernelbench_runner.cli --config configs/memory_source_collect.json $COMMON
$PY -m kernelbench_runner.memory_cli summarize --store memory --version exp-v1
$PY -m kernelbench_runner.memory_cli snapshot --store memory \
    --dest memory_snapshots/source_v1 --label source_v1

# 2) Seed run: generate ONE fixed starting kernel per eval task (optimize off,
#    memory off). This makes the O+ arms paired.
SEED=ab_seed_$(date -u +%Y%m%dT%H%M%SZ)
$PY -m kernelbench_runner.cli --config configs/memory_gen_off.json $COMMON \
    --experiment-name "$SEED"
# -> runs/$SEED/kernels/<NNN_task>/kernel_function.py

# 3) Four arms (each with its own --experiment-name)
# O- M-  and  O- M+  (generation-stage memory; unpaired, LLM stochastic)
$PY -m kernelbench_runner.cli --config configs/memory_gen_off.json    $COMMON --experiment-name ab_om_om
$PY -m kernelbench_runner.cli --config configs/memory_gen_frozen.json $COMMON --experiment-name ab_om_op
# O+ M-  and  O+ M+  (optimization-stage memory; PAIRED on the seed kernels)
$PY -m kernelbench_runner.cli --config configs/memory_control_off.json \
    $COMMON --experiment-name ab_op_om --starting-kernel-root runs/$SEED/kernels
$PY -m kernelbench_runner.cli --config configs/memory_frozen_unseen_eval.json \
    $COMMON --experiment-name ab_op_op --starting-kernel-root runs/$SEED/kernels

# 4) Report per arm: correctness rate, per-task speedup, geomean over comparable
#    tasks, plus retrieval logs. Report O- (transfer at generation) and O+
#    (optimization) separately, and note that O+ is paired while O- is not.
```

Fairness notes:

- `random_seed` seeds **evaluator inputs and the contract test**, not LLM
  sampling, so two unpaired arms generate different kernels. For the O+ arms use
  `--starting-kernel-root` (paired) to remove generation variance; for O- arms
  compare repeated runs (`n >= 3`) instead of a single pair.
- Enabled memory injects extra prompt tokens; record that cost.
- `--starting-kernel-root` reuses `<root>/<NNN_task>/kernel_function.py`; if a
  task file is missing it falls back to normal generation.

## Numerical precision contract

Benchmarking only runs after all correctness trials pass. A
dtype/precision-contract violation (e.g. a bfloat16-only kernel for a float32
task) is recorded as a **correctness failure** and never earns performance
credit (no `candidate_latency_ms`, no `speedup`).

Two mechanisms enforce the contract:

- **Generation** verifies candidates against a self-contained project-contract
  test (`kernelbench_runner.project_test`) instead of an LLM-generated test:
  seeded float32 inputs, structural comparison, `torch.allclose(rtol=atol=1e-3)`
  and an explicit output-dtype match. The direct route uses it as its test; a
  Fuser-composed kernel is gated on the same test and falls back to the direct
  route if it fails. Disable with `--no-generation-project-contract`.
- **Evaluation** pins the reference/benchmark precision policy; by default
  `torch.backends.cudnn.allow_tf32 = False` and
  `torch.backends.cuda.matmul.allow_tf32 = False` so correctness is not
  confounded by a hardware TF32 path. The policy is recorded in
  `kernelagent_benchmark_result.json` (`metadata.precision_policy`). Override
  with `--correctness-allow-tf32`.

## Hard rules

- Do **not** use Docker here, and do not run `scripts/build_a30_image.sh` or
  `scripts/server_check.sh`.
- Do **not** install Python dependencies into the system interpreter; use the
  `kernelagent` venv.
- Do **not** modify `configs/kernelbench_l1.example.json`, KernelBench task
  files, or KernelBench's upstream evaluator. Use a temp config/CLI overrides.
- Do **not** use KernelBench's `eval.py`. Evaluation goes through
  `kernelbench_runner.evaluate_one` only.
- Never commit `.env`, `runs/`, `.fuse/`, `triton_kernel_logs/`, `memory/`,
  `memory_snapshots/`, or key values.

## Common failure modes

- **`No module named 'torch'` / `'dotenv'`**: you used system `python3.10`.
  Use `/data/root/venvs/kernelagent/bin/python3.10`.
- **`Using SOCKS proxy, but the 'socksio' package is not installed`**: the
  selected venv is missing SOCKS support even if already activated. Install
  `httpx[socks]` in that venv; this is now a declared project dependency.
- **DeepSeek `Invalid n value` / mock seed fallback**: DeepSeek supports only
  `n=1`. The provider now makes independent concurrent single-response calls
  to preserve the configured candidate count; seed API errors propagate instead
  of becoming mock kernels. Discard runs that used mock fallback.
- **Run stops after the first task**: the launcher was killed with its process
  group (e.g. a foreground wait timed out). Relaunch with `setsid`.
- **`generation_failed` with empty content**: reasoning overflow on a model
  whose completion budget is too small (see the `deepseek-flash` note above).
- **Another run's results vanished**: `runs/` was cleaned. Confirm the Git root
  and `runs/` absolute path first; only clean `$(git rev-parse --show-toplevel)/runs`.
- **Memory seems to do nothing**: `collect` writes evidence without retrieving.
  `frozen` and `continual` retrieve during generation even without `--optimize`,
  and during optimization when enabled. An initially empty continual store has
  no experience for the first task; inspect subsequent retrieval logs and
  `metadata.memory` to verify collection and reuse.
- **Frozen mode errors on startup**: `frozen` requires `--memory-snapshot-dir`
  (or `memory_snapshot_dir`); create it with
  `python -m kernelbench_runner.memory_cli snapshot`.
