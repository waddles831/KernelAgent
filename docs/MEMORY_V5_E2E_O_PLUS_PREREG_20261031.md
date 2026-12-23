# End-to-end O+ online-memory study: prospective specification

Status: design only, not launched or reviewed. Recorded 2026-10-31 UTC while
existing generation ablation was running. No current configs are modified.
Current generation results are development evidence; this document does not
retroactively preregister them. Changes to this specification must be versioned
before any new study calls, with reasons and prior evidence disclosed.

## Question and estimand

Does a private, accumulating cross-task memory improve independently generated
and three-round optimized kernels relative to disabled and random retrieval?
The estimand is the online policy effect with endogenous histories, including
initial generation, optimization, ordinary failures and memory overhead. It is
not a pure ranking effect on a shared corpus. Fixed-initial-code optimization
remains a separate conditional mechanism experiment.

## Arms, tasks and replication

Use normal / disabled / random policies, each with independent empty memory and
response-cache namespaces. All arms independently generate initial candidates;
no starting_kernel_root, imported bank, cross-run candidate or same-task old
solution. Preserve current-task feedback and incumbent identically in all arms.
Development sequence: [1,14,17,33,50,54,57,62,65,74], ascending. Primary targets:
[14,54,57,62,65,74]; [1,17,33,50] are accumulating auxiliary tasks and count in
costs and an all-task secondary analysis. Use independent new seeds
[3042,4042,5042]. Matching seeds are a block label, not a guarantee of identical
API randomness or a substitute for independent trajectories.

After development review and freezing implementation, conduct a separate O+
transfer study with fresh empty stores and seeds [6042,7042,8042], sequence
[1,6,12,17,33,34,47,50,66,84], primary targets [6,12,34,47,66,84]. These tasks
were used historically and are already reserved for the current O− transfer;
they are not globally unseen or an untouched holdout after that exposure.
Any further implementation tuning on their results requires an additional
prospective holdout or an explicit loss of holdout status.

Each repeat compares all three policies on one A30. Rotate execution order:
normal/disabled/random; disabled/random/normal; random/normal/disabled.
Development and transfer together require 180 task executions, including 72
auxiliary executions; no launch before current campaign scheduling and review.

## Frozen execution contract

Before launch, save exact revision, dirty diff, source hashes, resolved configs,
prompt snapshots, protocol fingerprints and fairness checks. Use semantic-v3,
explicit-state-v1, phase-v2, IEEE FP32 and original task shapes. Candidate count
4, search budget 5, O+ exactly three optimization rounds, memory prompt budget
6000 characters, and all timeouts/model settings copied from the reviewed
current small-study config. Resolve and compare effective limits rather than
inferring them from top-level config. Snapshot the exact model/API identity.
Any material change invalidates a claim of identical protocol with prior runs.

Each run owns its empty memory UUID and directory. Only committed earlier tasks
in its own trajectory may be retrieved. Same-task and future-task exclusion,
profile ownership, transformation preconditions and adoption schema2 apply.
Normal and random retain their declared retrieval rules. Disabled retains the
same short-term optimization feedback but exposes no cross-task retrieval.

## Outcomes and interpretation

Report all planned tasks, correctness and generation success, final valid
kernel coverage, geometric mean and median speedup over torch.compile, and
paired normal/disabled and normal/random ratios. Preserve missing/failed tasks
explicitly; report joint-success timing ratios as conditional, alongside all-
planned-task fast-p style fractions at thresholds 1 and 2. Do not silently
impute speedups for missing kernels or select a denominator after seeing data.
Report primary targets and all tasks separately, each replicate separately,
operator strata and task position. Show initial-generation versus final-kernel
outcomes and gains within optimization, distinguishing total policy effect from
optimization-only effects. Three independent trajectories give weak uncertainty
resolution; report replicate dispersion and paired log effects transparently.
Task bootstrap is descriptive task variability, not independent LLM repetition.

Trace exposure IDs, their source task/code/protocol, applicability reasons,
reported adoption/rejection, actual code changes, profiles and measured results.
Model adoption claims alone do not establish use or causality. Compare exposure,
valid adoption and realized effects including negative cases. Track profile-
ineligible and empty-retrieval cases. Record all API attempts, tokens, latency,
GPU/measurement time, recovery cost and auxiliary tasks, including failed work.

For apparent mechanism examples, freeze exact before/after implementations and
verify correctness with the frozen evaluator, then independently alternate
paired measurements in at least three fresh processes on the same idle GPU.
These establish implementation effects only; retrieval causality requires arm
comparisons and exposure evidence. Select examples using a disclosed symmetric
rule covering largest improvements, largest regressions and near-zero effects;
include all selection candidates in the report, not just favorable examples.

## Gates and stopping

Do not resample candidates, tasks or seeds based on performance. Retain ordinary
failures and regressions. Only confirmed infrastructure failure permits recovery
with original evidence/cache and valid same-lineage prefix. Do not edit active
reviewed configs. Internal approval requires actual content review with precise
input hashes; no pre-filled passes. Study launch needs a dedicated isolated
manifest/controller and collision checks; this document grants no launch state.

The current 27-run study must retain its scope and results. Before formal full
runs, review development and transfer honestly, freeze one common implementation
and protocol, then independently start O−M−, O−M+, O+M−, O+M+ on ascending L1
1–100 with separate empty stores. Historical four-arm data remain historical.
No claim of self-evolution follows from a functioning pipeline or isolated fast
kernels. Negative or inconclusive memory effects remain valid outcomes requiring
boundary analysis; they must not be converted into positive claims.
