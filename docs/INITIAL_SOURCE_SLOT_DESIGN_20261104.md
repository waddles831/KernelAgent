# Initial source slot: opt-in runtime implemented; experiments pending

The known-useful archived option did not improve the completed text-context
contrast. The next hypothesis is direct reuse of an owned earlier program in an
existing initial-generation slot. This is not a demonstrated benefit and is not
authorization for a new experiment or a replacement for exhausted outcomes.

## Actual entry and selection behavior

`kernelbench_runner.runner` invokes `kernelbench_runner.generate_one`, which
builds generation memory, constructs `Fuser.auto_agent.AutoKernelRouter` and calls
`solve`. The direct route constructs `TritonKernelAgent`; `_generate_kernel_seeds`
returns strings and `generate_kernel` passes these to `WorkerManager`.
The router can also choose Fuser or fallback; implementing only the direct agent
cannot establish coverage of the benchmark entry.

In fair-comparison mode `WorkerManager.run_verification` runs workers in index
order and returns the first successful result. Later seeds need not execute.
Each worker receives the same refinement-round limit. Thus inserting an earlier
program into index zero would prefer it based on correctness, not speed, and
could spend model refinement on it after failure. Simply appending it instead
can leave it entirely unevaluated. Neither behavior tests the intended hypothesis.

## Read-only qualification component

`kernel_memory.initial_source_plan.build_plan` defaults off and cannot itself
execute anything (`runtime_enabled=False`). Its separate `initial-source-plan-v1`
identity denotes qualification/reservation. The opt-in runtime below consumes
this plan and records a distinct execution identity. An explicit plan:

- Requires generation-phase normal continual quality-v5 memory and the target
  semantic-v3/explicit-state-v1 contract, with at least two initial slots.
- Ranks earlier verified records by task similarity, recency and stable record ID.
  Operator overlap and environment compatibility qualify an opportunity only.
- Reuses existing owner/recovery-lineage and exact source-hash checks. It never
  imports an archive or invents a namespace. Corrupt/outside evidence raises;
  absent artifacts are logged and the next eligible record may be considered.
- Requires syntactically valid code with a top-level `kernel_function`. This is
  only a static wrapper gate; argument/state compatibility and target semantics
  remain untested until actual execution.
- Reserves one existing final index, reduces requested model seeds by exactly
  one, and records source origin/hash/owner/cutoff with outcome `not_executed` and
  zero source refinement. With no qualified source all model slots remain.

It performs no GPU work, paid request, ingestion, target timing or acceptance.
It does not inspect target performance to choose an attractive source.

## Runtime contract implemented

RunnerConfig adds `generation_selection_protocol=timed-all-v1` (default legacy)
and `memory_initial_source_protocol=initial-source-slot-v1` (default off). Both
are included in prefix identity when enabled; defaults preserve old identities.
Both comparison arms must enable timed-all selection. Source slots additionally
require normal continual owned quality-v5 memory, at least two candidates, and
no simultaneous optimizer source-slot-v1. Fresh fair semantic-v3,
explicit-state-v1, phase-v2 and generation traces are mandatory. Starting-kernel
reuse is forbidden. These fields are available through JSON runner config.

`runner` passes a credential-free exact dataclass config to `generate_one`, which
reserves an exclusive launch marker before retrieval (including paid selectors).
Duplicate entry preserves original metadata and makes no new retrieval/model
call. Command/config mismatches fail. The new route bypasses AutoKernelRouter,
Fuser and fallback, using the existing KernelAgent template/provider/parser and
VerificationWorker. Memory delivery and owner/target must match the configured
arm. Legacy routes remain on their old selector.

`timed_generation.execute` journals all fixed slots before actions. Model slots
are requested in index order at temperature `0.8 + 0.1*index`; source replacement
removes only the last index. This is a separately versioned sampling policy,
shared by the new arms, not a replay of historical native multi-completion draws.
The calibrated DeepSeek provider REMOVES temperature from the effective request.
Distinct model draws therefore depend on per-task/per-slot cache directories,
not different temperature values. The initial 1c85fb8 prototype could replay the
same first seed across slots; it was never run as an experiment. That cache bug
is fixed before any new online launch. Both arms now pass actual target task IDs,
including memory-off; generation/refinement cache scopes restore the outer cache
setting afterwards. Cache event call IDs must prove independent cache misses.
Malformed replies consume their indices without compaction or replacement.
All seeds are requested before verification. Model candidates receive at most
`search_budget-1` repairs; source candidates receive zero and must remain exact.
Provider calls and verification attempts are capped before another call/test,
not merely counted afterward. The source slot has a distinct non-model origin.

Every nonempty candidate is target-verified. Each passing final program gets one
isolated correctness-gated evaluator process, using the same semantic contract,
seed, precision, timing policy and three alternating samples in both arms.
Failed correctness candidates are not timed. Select the lowest positive validated
median latency, breaking exact ties by candidate index. Even after an early
success, later slots execute; no implicit preference for the source. Full
evaluation hashes/trials/precision/sampling are checked using completed_evaluation.
The ordinary final task evaluation still runs afterward in both arms.

Missing/invalid usage preserves the raw reply and holds the batch. Infrastructure
or timeout errors in verification stop before refinement. Incomplete, stale or
nonterminal measurement evidence holds; no partial winner is promoted. A timed
measurement observation timeout records the original PID without restarting or
killing it in the adapter. The parent runner retains its existing process-group
cleanup policy and stops the campaign on held/missing/inconsistent generation
metadata. Normal all-candidate failures remain completed negative task outcomes.

Each source execution records owner, earlier task, exact SHA, phase, zero repair
budget and actual outcome. Collector retains every slot, including failures and
malformed responses, and distinguishes absolute target timing from parent-relative
gain. Facts distillation understands the new source identity and rejects changed
source/owner/cutoff/phase/refinement provenance. Task records preserve initial
selection provenance with an explicit warning that later optimization can change
the final program. Model adoption reports are separate from physical source reuse.

Per-task reservations: N candidate slots; M generation requests; M*(S-1) repair
requests; M*S+(N-M) verification attempts; at most N measurement processes, where
M=N or N-1 and S=search_budget. Unused source repair capacity is not recycled.
Logical starts and original generation/refinement response usage are recorded.
The measurement counter is `measurement_slots_started`: entering a measurement
callback does not prove a GPU child launched. Actual PID/process files carry that
evidence separately. Runtime inputs, exact caller messages/settings, effective
provider API parameters (including precision system message and phase token
overrides), and raw replies/errors/transport metadata are preserved before use.
Request costs exclude retrieval and do not infer HTTP calls, dollar billing or
isolated compilation/autotune cost. Process wall time includes compilation and
autotuning, whose separate cost remains unknown. Equal slot ceilings do not imply
equal actual total cost, especially versus the old early-return selector.

Explicit `llm_retry_policy=single-attempt-v1` now prevents a second HTTP attempt
on timeout or retryable status. It requires the calibrated official DeepSeek
endpoint and fair phase policy; unsupported providers are rejected before a
call. It has a distinct prefix identity and effective attempt limit of one.
The setting also propagates to semantic selection and task-boundary distillation
providers, whose historical default remains per-attempt-v1. Existing retry
policies are unchanged. A bounded functional smoke must explicitly choose single
attempt; logical candidate limits alone do not bound transport attempts.

## Read-only artifact checker

`scripts.audit_timed_generation` compares the journal with saved raw inputs,
template/test reconstruction, original provider-call/reply records and raw HTTP
events/cache events. It requalifies source choices using the actual owned store,
earlier-task cutoff and unchanged artifacts, verifies fixed indices/no extra
requests/seeds/processes, binds final code to seed/refinement replies, and checks
actual verification files/observations, evaluator commands/hashes/contracts and
lowest-latency/tie selection. It checks usage sums without estimating dollars or
isolated compilation cost. Complete failures, malformed replies and malformed
repairs remain outcomes; held/running batches cannot have a selected winner.

The CLI takes the task's `timed_generation_config.json`, problem and session
directory, and writes a new exclusive audit JSON. `passed` means mechanical
artifact consistency, while `complete` separately records full slot completion.
A partial consistency pass is not completed functional coverage. This checker
does not replace the frozen study's input/runtime bindings, actual handle
inspection, manual code review, fresh online lineage checks or efficacy design.
So far it has only been tested on explicitly synthetic CPU fixtures, with no
new real online evidence.

## Remaining experimental work

Initial generation now also supports an explicit shared replicate/task/slot/
phase/draw replay scope across arms, with attested original request/HTTP/cache
provenance; see PAIRED_GENERATION_REPLAY_20261104.md. Private memory remains
separate. This preserves corresponding-request noise control while keeping
distinct candidates and repeats independent. Later O+ worker pairing is still
outstanding, so this is not a fully paired four-arm release gate.

The opt-in generation_control_path + generation_control_sha256 now implement a
shared pre-action ledger for the bounded O−/search1/no-paid-memory-helper case.
They add a control-policy prefix identity, effective-request token reservations,
full remaining phase/process wall reservations and one-shot recorded admissions.
GPU environment collection is isolated from the generator host. CPU/FakeTensor
task probes explicitly hide CUDA and are accounted separately. This does not yet
provide controls for the eventual O+ full matrix. The first functional prereg is
INITIAL_SOURCE_ONLINE_FUNCTIONAL_PREREG_20261104.md; its driver freezes exact
source/config/problem/control/package bindings and forbids restart/replacement.
Actual preparation, launch and outcome must be separately recorded in the handoff.

This is CPU-tested integration, not a completed GPU/online experiment or benefit
claim. Before paid execution, freeze a bounded functional trajectory with fresh private memory/cache, explicit
GPU admissions, global exclusion, token/time/measurement reservations and no
replacement/resume. A short own task1→task2 trajectory with two slots and one
verification attempt is a possible functional test, not yet preregistered here.
Its newly generated source may have no incremental target utility; historical
calibration must never seed that live namespace. Do not interpret functional
success as meeting a positive-transfer efficacy gate.

Only a separately preregistered opportunity-qualified comparison can evaluate
benefit. Its control uses the same timed-all selector and measurement ceilings;
compare actual model and compilation/autotune costs as well as target performance.
Archive calibration is neither live M+ ownership nor heldout evidence. Exhausted
studies stay exhausted. Full400 remains HELD and all independent/heldout/ablation/
mechanism/repeat requirements remain outstanding.
