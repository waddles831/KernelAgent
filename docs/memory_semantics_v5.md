# Memory v5 development and experimental gates

Current runtime policy: every experimental arm starts from its own empty online
store. Shared/frozen source-bank plans below are historical diagnostics, not a
permitted launch path. See `memory_run_isolation.md` and `ACTIVE_PROTOCOLS.md`.

This branch is isolated from memory-v2 and its completed formal results. Old
cases retain their original protocol; they are not relabelled v5 or seeded into
new stores. Historical traces may only be used in separately named offline
regression evidence.

## Profile attribution

`launch-attribution-v1` captures one steady-state invocation through explicit
cudaProfilerStart/Stop after warmup/autotune. No numeric launch cap silently
clips the range. All launches, names and durations remain in raw CSV and parsed
metadata. A completion marker is required. The dominant component may support a
state only if its observed duration share is at least 80%; mixtures, missing
durations and incomplete captures remain unattributed. This threshold is an
explicit attribution heuristic, not proof that all other program costs vanish.
States become bottleneck-state-v3 and never match historical last-row states.

## Conditional experience

quality-v5 retains actual source changes and measurements separately from
proposals. Conditions include operator hints, exact input shape/stride/type,
module configuration, IEEE precision, explicit invocation, profile attribution,
state signals and source primitives/tiling. Tile parameter updates and observed
rewrites are implementation cases, with stated adaptation prerequisites.
Regressions remain counterexamples with unexplained boundaries unless evidence
supports a stronger explanation. No single observation establishes reliable gain.

External promotion requires exact source/condition hashes, successful semantic
verification and positive paired alternating timing in at least three separate
sessions. Raw repeat artifacts are hash-checked again during retrieval. The
conservative lower-effect gate is a screening rule for an observed implementation
pair, never a general mechanism or cross-shape guarantee. No experiences have
been promoted merely because this code exists.

Normal retrieval combines measured state matching and implementation
prerequisites. Random retrieval samples earlier protocol/precision-compatible
cases without relevance ranking, retains mismatch labels, and permits rejection.
Disabled retrieval emits no context. Diversification prefers one source-task /
transform combination, with at most one explicitly labelled negative context.
It does not discard raw negative evidence.

## Adoption

One existing generation/optimization response records adopt/adapt/reject/no-match,
source IDs, applicability reasoning, planned changes and prerequisite checks.
No extra decision request, token allowance, or response retry is introduced.
Missing/malformed decisions are recorded as such. Actual diff, verification and
measurement are separate execution evidence; self-reported adoption is not
causal attribution. Structured decisions persist through attempt export and
conditional experience construction. Generation decisions may use a JSON
comment in emitted Python so extraction does not discard them.

## Preregistered small ablation

Prepare with scripts/prepare_memory_v5_ablation.py. Three independent generation
seeds: 42,1042,2042. Each has its own fresh source store, and every arm has an
independent response-cache namespace. Source tasks: 1,17,33,50. Development:
14,54,57,62,65,74. Policies: normal/disabled/random. Target stores retrieve from
one frozen reviewed source bank per repeat and cannot ingest target experience
into it. Fixed-candidate optimization on 57/65 is supplementary, and requires an
exact pinned-source manifest; it cannot replace end-to-end generation evidence.

Transfer tasks 6,12,34,47,66,84 are held out from v5 tuning. Historical v4 L1
results already exist, so these must not be called globally unseen benchmarks.
Development results must be reviewed before transfer configs are released.

Candidate count4, search5, phase-v2 token budgets, original task shapes, FP32 IEEE,
semantic-v2 five trials and existing benchmark sampling remain fixed. Primary
GPU-step deadline900s, final evaluation1200s, generation5400s, optimization7200s.
Failures are outcomes; only confirmed infrastructure errors permit preserved-
cache recovery. Both target/kernel selection and stopping rules must be fixed
before observing performance. Full experiments remain disabled until real GPU
and source-bank checks, delivery/adoption audit and development ablations pass.

## Request retry and effective timeout contract (2026-10-31)

`per-attempt-v1` replaces nested SDK retries for v5 requests. At most two
transport attempts are made, with SDK max_retries=0 and a fresh full phase
deadline for each attempt. There is a two-second backoff. Timeout, connection,
408/409/429 and 5xx errors can retry; other 4xx errors, caller cancellation,
and completed responses (including empty/truncated/malformed candidate code)
never cause a transport retry. Token/reasoning/search settings are unchanged.
The optimization request remains600s per attempt, not a shared600s across both.
The complete optimization stage remains7200s; increasing the stage deadline
cannot fix an earlier600s request cutoff. Failed-attempt usage may be unknown;
logical response counts and observed HTTP attempts are reported separately.

Historical full data support fixing retries before increasing the total limit:
O+M+ had304 completed optimization requests (median95.32s, p95=209.93s,
max364.46s) and four optimization API timeouts around600s. O+M− had300
completed optimization requests (median84.09s, p95=187.94s, max361.56s)
and five optimization API timeouts around600s. These counts include actual
initial/recovery event files, not cache replay events. They do not establish
that future requests will always complete within the chosen limits.

The hidden1800s NVIDIA worker deadline is replaced under `explicit-v1` by
`optimization_worker_timeout_s`, defaulting to the configured whole-stage
limit. Timeout cleanup snapshots and terminates only that worker's descendants,
including new-session NCU processes, with PID-start-time checks against reuse.
Fuser composition verification now receives `test_timeout_s` rather than always
using2400s. Optimizer benchmark, profiling and GPU lock acquisition all consume
explicit environment values derived from configuration.

New configuration fields:

- `timeout_protocol`: auto (v5 or supplied overrides select explicit-v1), legacy,
  or explicit-v1. Explicit overrides under legacy are rejected, not ignored.
- `optimization_worker_timeout_s`: defaults to optimization_timeout_s.
- `optimization_benchmark_timeout_s`, `optimization_profile_timeout_s`: default
  to agent_test_timeout_s (900s in this campaign).
- `optimization_gpu_lock_timeout_s`: defaults to optimization_timeout_s.
- `llm_phase_timeouts_s`: optional per-phase override map. For example,
  {"optimization":900} changes the request attempt limit. Raising only
  llm_timeout_s does not alter the versioned phase-v2 default600s;
  llm_timeout_s caps each attempt, not the complete retry sequence.
- `llm_retry_policy`: auto, shared-deadline-v1, or per-attempt-v1.

An independent CPU-only consumer subprocess checks config-to-environment wiring:
`scripts/audit_timeout_configuration.py`. Run-level `effective_timeouts.json`,
optimizer-level `effective_timeouts.json`, benchmark and profiling timeout
contracts, and request transport events expose expected and execution values.
All30 preregistered v5 configurations passed the wiring audit. Existing live
processes retain their launch-time environment; new subprocesses load the new
implementation. Already completed candidates/responses are not regenerated.
Old v1-v4 configurations keep explicit legacy behavior for reproducibility.

The retained short constants are control-plane budgets (NCU version detection,
GPU identification, CPU-only factory probing, process polling/cleanup) or
versioned phase defaults. They are not hidden substitutes for the configured
optimization stage budget. The legacy non-DeepSeek sync-client retry setting
is not used by the calibrated DeepSeek async transport, which logs SDK retries0.

## Source-bank logging audit repair (2026-10-31)

All three source runs completed four tasks, but the bridge's retrieval log
serializer omitted experience/applicability while the actual rendered prompt
contained them. The audit therefore falsely inferred old protocol, duplicate
unknown transforms, and same/future tasks from missing fields. New v5 logs
retain both fields. For old logs the audit recovers only the explicitly rendered
source task, role, transform kind and applicability from the exact SHA256-pinned
prompt. Missing/ambiguous/truncated fields fail closed. It does not invent full
conditions or edit the original store. Each recovery is counted in the audit.

Original adoption decisions remain unchanged, including invalid references to
local attempts/reflections or inherited generation IDs. Future optimization
prompts enumerate the current cross-task IDs and require no_match/items=[]
when empty, explicitly excluding local history and stale parent-code comments.
This improves prospective attribution; it does not retroactively validate old
self-reports or prove implementation/adoption causality. Source content review
and independent paired qualification remain separate gates before any targets.
Driver restart reuses completed sources and the live guardian.
