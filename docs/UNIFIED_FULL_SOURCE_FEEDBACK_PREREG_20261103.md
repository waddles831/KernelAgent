# Unified full100 protocol, prepared before execution

Prepared batch: `runs/memory_v5_unified_full_source_feedback_20261103`.
Four fresh arms, each ascending L1 tasks1–100, seed41042, no historical outcome,
initial solution, response cache or memory import. The completed negative
development/holdout studies remain separate. Goal/benefit is not established.

Common: deepseek-flash direct API, phase-v2, semantic-v3 five correctness trials,
explicit-state-v1, IEEE FP32, original task shapes, four generation candidates,
search budget5, greedy optimization with3 rounds for O+, qualified timeout and
benchmark/cache policies unchanged. All new O+ uses source-diff-v1 short-term
feedback equally. M+ uses private continual quality-v5 memory, facts-v1 LLM
consolidation, semantic-applicability-v3 selection, hypothesis delivery enabled,
max3 delivered items/16000 context characters. M− is genuinely off: no retrieval,
consolidation or semantic-selection calls. Memory compute overhead is part of
the system treatment, not compute-matched ranking evidence.

GPU0 runs O−M+ then O−M−; GPU1 runs O+M− then O+M+. Each memory pair shares
hardware; order is counterbalanced across optimization strata, with temporal
order remaining a limitation. This full study has one trajectory per cell;
previous independent small-study repeats do not become repeats of this revision.
No task bootstrap can replace independent LLM repetitions.

Primary outcomes: planned/observed/correct coverage, paired control/treatment
candidate latencies for M+ versus M− within each O stratum, with geometric mean,
median, >2% gains/losses and all100 per-task outcomes. Also compare optimization
within each M stratum, report interaction, position/operator strata, exposure,
declarations, code changes, incumbent retention, failures and observed costs.
Speed summaries condition on joint correctness and disclose missing denominators;
all failures remain in success-rate reporting. Do not discard outliers or select
favorable tasks/seeds. Early stopping of a trajectory by budget is incomplete,
not a smaller completed study. Full population performance can be negative.

Cost scope:400 planned task outcomes, no new prerequisite broad factorial/smoke.
Rough estimate60–100 million tokens from observed component-study usage; this
is neither billing nor a hard upper bound. Before launch implement and verify
an aggregate120-million observed-token stop at task boundaries. In-flight tasks
can overshoot; missing provider usage can undercount actual billing. Preserve
valid prefix and require inspection rather than retry when cost stop triggers.
No performance-dependent retries/stops. Confirmed technical recovery follows
existing retained-prefix rules; ordinary invalid replies/regressions remain.
Three technical recoveries in one arm request inspection at the next task
boundary instead of allowing indefinite automatic retries. Cost logs are checked
every60s locally; three consecutive accounting failures also request a boundary
stop. Terminal calls copied during recovery are deduplicated by call identity.

Launch remains disabled until source/config/problem fingerprints are frozen,
actual configuration/content checks pass, cost stop is verified and duplicate
process guards are checked. No additional user permission is required; this is
an internal concrete evidence gate. Runtime sources stay frozen during execution.
Historical runs use archived identities and must not be resumed into this bundle.
