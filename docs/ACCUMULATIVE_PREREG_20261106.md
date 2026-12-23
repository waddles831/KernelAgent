# Frozen paper prereg: blocked prequential cross-task self-evolution

Version 1, 2026-11-06. PAPER SPEC ONLY; not executed, not launch authorization.
Supersedes the future 2×2 full400 objective and earlier longitudinal draft where
conflicting. The live stratified_medium_20261105 is unchanged, capped diagnostic.
No model/GPU calls or runtime changes made for this prereg. Scientific decisions
below are frozen; runtime ownership/config/problem hashes must be bound in a
reviewed execution manifest before launch. That binding cannot change hypotheses,
task order, budgets, gates or treatment without a prospective amendment/review.

## 1. Decision before any new experiment

Let local04 finish the two remaining arms, without edits/recovery/extension.
Any new local or API error: task-boundary hold, no retry, preserve partial and
produce final medium report. This medium-specific rule supersedes standing API
retry permission. No resuming other runs. Existing Nov8 07:29:45Z wall and12M
cumulative token boundary remain. Only final existing evidence may be analyzed.

Medium is NOT a PASS gate: O−primary GMR1.033380537 already failed. Its O+ result
can support considering a DIFFERENT all-candidate-context longitudinal study
only if all16 primary tasks are jointly correct for O+control/null/M+, coverage
complete, no unresolved implementation failure, and log(GMR_Mplus/control)<−B,
where B=mean(abs(log(T_null/T_control))) on those16, as originally preregistered.
Task63 separately; not a memory signal. Negative/null/unidentified/partial means
NO LAUNCH of400 under the current mechanism. State bounded no stable detected
benefit; change mechanism/question prospectively, no experiment ladder.

After BOTH medium final report AND this frozen prereg are delivered, make ONE
launch/no-launch review. Launch additionally requires prereg reviewed and GPU
admission; never infer approval from an idle GPU or automatic goal continuation.
No intermediate pilot, control probe, GPU check series or new experiment.

## 2. Primary allocation, exact sequence and source provenance

O+ optimization AND NCU in BOTH arms. M+ versus M− differs only in access to
cross-task memory; both retain task-local optimization/NCU history.100 tasks,
2 arms×2 seeds=400 outcomes. Run seeds241110 and241111. Split seed241109 is
separate and unchanged. Both arms AND both seeds share the exact block/within-
block order in ACCUMULATIVE_SPLIT_241109.json. No order robustness claim.

F1→H1→F2→H2→F3→H3→F4→H4, F20 each, H5 each.63/82/83 participate in F2/F3/F4
respectively, with diagnostic labels; INCLUDED in primary denominators and source
promotion, also report separately. Strict80/20 selected by user. Existing HIDs
and F relative order preserved from prior metadata-only split; three diagnostic
IDs appended into the three vacant fold positions. No performance-based redraw.

F1:14,39,9,95,15,99,38,4,71,77,28,69,41,49,90,70,19,68,55,47
H1:29,44,3,72,74
F2:43,54,81,48,18,10,60,46,22,89,24,94,34,84,21,17,88,85,75,63
H2:31,80,98,33,61
F3:40,13,45,8,30,92,5,51,20,57,86,65,2,67,96,56,35,50,79,82
H3:66,11,91,97,58
F4:36,1,76,87,78,53,7,25,32,16,12,93,73,64,27,100,37,59,42,83
H4:23,6,52,62,26

Family labels/task source hashes and deterministic stratification are in the
split. Nine families; held-out counts conv7,matmul3,activation/elementwise3,norm2,
pooling1,reduction1,scan1,loss1,attention1. At-least-one applies to20, not eachH5.
Task97 singleton attention has no same-family source; retain, do not invent edge.
Historical L1 outcomes were already seen, including medium/pilots: freeze before
NEW outcomes, not a claim of historical outcome naivety. No old kernel, result,
external memory or cached response seeds a new trajectory. Main arms have own
namespaces per seed. Any intentional within-seed replay of identical untouched
requests is disclosed and never called memory efficiency.

## 3. Opportunity graph (fixed before inference)

ACCUMULATIVE_OPPORTUNITY_MAP_241109.json binds116 directed edges and exact task
metadata (forward, factory/init, scalar/shape definitions, source hashes).
Each edge states semantic primitive, operator/shape adaptation and numerical
constraints. Only earlier COMPLETE Ffolds can supply an edge: Fk sees F1..k−1;
Hk sees F1..k. Same-fold, Hsource and cross-seed edges forbidden. Opportunity is
fixed eligibility, NOT observed successful memory construction/retrieval/adoption.
Do not relabel an opportunity after refusal, failure or observed speedup.

Eligible counts: F1 0/20,F2 7/20,F3 14/20,F4 15/20; H1 1/5,H2 5/5,H3 4/5,H4 5/5.
Groups describe transferable context/ideas, not permission for exact source-code
reuse or algebra/precision substitution. Retarget masks,axes,shape,strides,
epsilon,affine/state,output dtype,ties and accumulation according to target.
All task-level eligibility remains in the denominator if source generation
fails. Off-map delivered information is retained as exploratory; graph labels
remain fixed. Shared family alone is not an opportunity edge.

## 4. Blocked ingestion and implementation sites (NOT implemented yet)

For each seed/arm own canonical memory S_k contains only completed F1..Fk.
At Fk start, bind immutable read-only S_(k−1) and hash to every worker/phase.
Capture own Fk results in a nonretrievable staging store. No Fk outcome, failure,
code,feedback,artifact or summary can reach any later task of the SAME fold.
After all20 Fk outcomes terminal and committed, atomically promote staged evidence
into S_k; retain failures under quality-v5 ingestion, no cherry-picked successes.
Hash/source-ID allowlist and ownership preserved; no cross-arm/seed imports.

Hk binds read-only S_k; its outputs go only to evaluation evidence, NEVER staging,
canonical memory, summaries, retrieval indexes or later prompts. Repeatedly
running H would violate the400 allocation: each target evaluated once/arm/seed.
H provides four DIFFERENT5-target generalization sets at20/40/60/80 sources,
not a repeated-target causal time series. Raw latency differences between Hsets
are not proof of learning. Task-local history inside each Htask is permitted;
no Htask history survives into another task.

Current code needs these narrowly scoped changes only AFTER decision/review:
- kernelbench_runner/runner.py:_ingest_task_memory and post-result ingestion:
  route Fwrites to hidden staging, prohibit Hwritethrough, promote only at fold
  terminal; current per-task continual ingestion is insufficient.
- runner.py memory-config/write_store/retrieval_store creation: bind immutable
  own snapshot manifest/version at block start, separate read path from staging.
- kernel_memory/integration.py:MemoryBridge.__init__: currently rejects frozen
  runtime views and requires runtime-root/memory. Add explicit authorized OWN
  block-snapshot binding with namespace/ancestry/hash/allowed-ID checks. Do NOT
  use allow_historical_read=True or weaken ownership to bypass this restriction.
- kernelbench_runner/timed_generation.py:generation_context currently gates
  early slots under slot-zero-v1. For new study use existing anchor OFF setting
  and confirm all three contexts delivered; do not add source candidate slot.
- generation/optimization child memory payloads must use same snapshot, never
  staging. Preserve selected-kernel noise projection and real timing differences.
These are implementation requirements, not evidence of working behavior. No
runtime edits during medium. No new framework/helper/selector/worktree/test tower.
Execution remains held if block isolation or all-candidate delivery is unproven.

## 5. Treatment and equal computational budget

Use real DeepSeek+A30, semantic-v3,five correctness trials,float32 IEEE/noTF32,
explicit-state-v1,phase-v2,benchmark warmup1000ms/rep100ms,private compiler caches.
Both arms candidate_count3,cpu_worker_limit3,search1,identical timed-all fastest-
correct choice,O+greedy2,top1,bottlenecks1; same timeouts/max completion tokens,
API retry policy and NCU collection. No source candidate/replacement/additional
refinement or alternate selector. Ordinary wrong candidates remain outcomes.

M+ uses existing normal score-based retrieval (semantic paid selection OFF),
max3 eligible records from own snapshot, no imported code. Context consists of
measured conditions/change/failure boundaries; target contract always dominates.
Record proposed/accepted/rejected changes and concrete implementation evidence.
At task start choose context from target metadata and immutable snapshot; same
context is available to ALL3 generation candidates and both optimization rounds.
Snapshot and evidence budget cannot change in response to a favorable timing.
M− receives no cross-task context, but same within-task feedback/NCU budget.

Context max4096 provider-tokenizer tokens AND16000 characters per request; all
phases same cap. Use deterministic truncation preserving provenance/constraints.
Bind exact provider-compatible tokenizer/version in execution manifest before
launch; if exact equal-token controls cannot be constructed, HOLD (do not rename
character matching as token matching). Computational/candidate ceilings equal;
actual M+ context/HTTP tokens may differ from M− and must be reported. Empty
M− is not padded: equal-token irrelevant context is a SEPARATE content control.
No claim of equal paid cost from shared cache replay.

## 6. Separately budgeted causal/content controls:160 additional outcomes

These do not fit inside primary400. Proposed conditional total560, requiring
explicit launch review of separate allocation. No O−ablation or extra null40 is
included; adding either requires budget reallocation/amendment, not silent growth.

Content controls: same20 Htargets×2seeds×3 policies=120 additional outcomes.
Reuse each seed's original OWN S_k read-only at the matching Htime, not control-
branch-generated memory. Branches generate/evaluate fresh with same3 slots/O+/NCU
and no ingestion; no target solution/result from main H enters context. Main
intact M+Hresults supply the matched intact counterfactual, not new outcomes.
- Shuffled: cyclically map context bundles from the next Htarget within each
  frozen Hblock (last→first). Bundle construction uses source snapshot/metadata
  ONLY, never donor Hresults. Keep real source IDs, truth and provenance.
- Wrong-task: choose earliest eligible prior Fsource NOT on target's graph edges,
  not target task itself; fill up to3 distinct sources in frozen sequence order.
  Its real task IDs/conditions remain explicit. Do not fabricate measured facts.
- Extra-context-only: deterministic neutral, non-kernel prose, no source kernels,
  advice,optimization facts,task IDs or solutions. Exact tokenizer-token length
  matches corresponding intact task bundle, <=4096; no stronger completion budget.
All controls use the identical context-delivery location/wrapper. Inapplicable
context may be rejected; record rejection rather than force invalid adoption.
Freeze bundles/mappings and token matching before branch inference, before any
control outcome, using only already authorized source snapshots. No selection
of favorable controls. Accidental remaining eligible content under shuffle is
reported; cannot posthoc remove such targets to get “disappearance”.

Causal intervention: reset at F3 start,20 F3targets×2seeds=40 additional outcomes.
Fresh reset branch uses empty cross-task snapshot for ALL ofF3; intact main
F3 uses S2. Same task order/sampling controls/candidate/NCU budget; own task-local
optimizer state only. Neither branch ingests within F3. Reset branch NEVER
promotes into main F4; no swap/shuffle variants or repeat after null. Shared
pre-intervention S2 belongs to same seed's own M+lineage, with explicit read-only
branch authorization and no target outcome leakage. This is a matched SAME-task
causal intervention; before/after different tasks alone is not causal evidence.

## 7. Estimands, null band, missingness and claim gates

Let a_ts=log(T_Mminus,ts/T_Mplus,ts),positive=M+faster; T is final evaluator
latency, not internal generation/NCU timings. Average a_ts across TWO seeds for
each target to obtain a_t. Seeds are paired repeats, not independent task units.
Let d_t=log(T_Mminus,t,241110/T_Mminus,t,241111). For a fixed subsetS,
B_S=mean_t∈S(abs(d_t)); report exp(±B_S) as DESCRIPTIVE empty-memory band.
Two seed trajectories give one contrast, not a calibrated significance bound.

Primary prequential model on80 task-level averages:
a_t=intercept+family_fixed_effects+beta*x_t+gamma*opportunity_t+error,
x_t=#earlier-complete-Ftasks/60 (0,1/3,2/3,1). Family baseline alphabetic
activation_elementwise; no outcome-based covariates/subgroup selection.
Apply SAME design matrix to d_t: b_null,g_null. Report per-fold coverage,
GMR and distribution, beta (first→last exposure slope),gamma (adjusted opportunity
advantage) and per-seed estimates. Beta/gamma are associational across different
targets; matched intervention is needed for causal attribution. Exact source
count and actual delivered/accepted count also reported but do not redefine x.

Uncertainty:10000 task-cluster bootstrap draws within operator family, preserve
both seed records per sampled target, RNG241112,percentile95% CIs. Use same
bootstrap indices for matched policies/seed-placebos. If matrix unidentified or
interval unavailable, criterion unidentified, not pass. Held-out estimates:
pooled20 mean a_t, per-H5 descriptive points, opportunity-stratified summaries.
Do not pool H as a fifth prequential fold or claim raw Htime trend as learning.

Coverage prerequisite: at least95/100 correct in EACH primary arm/seed; in EACH
F20/H5 block M+coverage>=M−coverage. For confirmatory latency gates require ALL
80 prequential+20 Htargets jointly correct in both arms/seeds. Otherwise report
paired-correct conditional estimates, all failures and coverage, but strong
self-evolution claim NOT DETECTED (no failure imputation or hidden exclusion).
Infrastructure hold gives partial/unidentified, never mechanism pass.

Strong claim requires ALL (intersection claim, no choosing successful endpoint):
1. beta>abs(b_null) AND beta95%CI lower>0; also both seed point slopes>0.
2. gamma>abs(g_null) AND gamma95%CI lower>0; report all frozen eligible tasks,
   including refused/unused sources; no retrospective opportunity relabeling.
3. H20 mean a_t>B_H AND95%CI lower>0; per-Hpoints/coverage also reported.
4. Each content-control pooled Hadvantage has90%CI inside±log(1.05) (equivalence
   to no meaningful5% advantage), AND intact-minus-control advantage95%CI lower>0.
   Mere nonsignificance under wrong/shuffled content does NOT prove disappearance.
5. Reset F3: mean log(T_reset/T_intact)>B_F3 AND95%CI lower>0, coverage reset vs
   intact disclosed; no success if gains result from dropping failed targets.
6. No unresolved leakage, fidelity, profiling or ownership defect, all coverage
   prerequisites satisfied. Full retrieval→adoption→implementation→performance
   trace: eligible/delivered/accepted/implemented/correct/final-better denominators.
For each planned positive endpoint report unadjusted CI and Holm-adjusted tests
across beta,gamma,Hmean,3 intact-control contrasts,reset (7 tests). Claim requires
all7 adjusted p<=.05 in addition to band/equivalence gates. Bootstrap one-sided
p=(1+#centered-bootstrap errors>=observed estimate)/(10001); signs fixed above.
Equivalence uses the specified90%CIs, all three must pass. This strict composite
is intentionally hard to satisfy; do not loosen after null.

## 8. Power plan and bounded negative interpretation

ACCUMULATIVE_POWER_PLAN_241109.json uses fixed actual80-task design matrix,
normal .05 two-sided/80% power,task-level averaged-seed residual sigma .1/.2/.3.
Not fitted to current medium outcomes. MDE log multipliers: beta1.06828*sigma,
gamma0.82779*sigma,Hmean0.62645*sigma. At sigma.1, detectable effects about
11.3%,8.6%,6.5%; at sigma.2 about23.8%,18.0%,13.3%. Family dependence, band gates,
Holm/strict conjunction and failures can only worsen this simple planning power.
These calculations are optimistic analytic sensitivity, not a power guarantee.
5% target log(1.05)=.04879 is likely underpowered at these variances. Do not call
absence of a signal proof of zero benefit. Goal completion requires actual
above-band longitudinal/opportunity/held-out/control/intervention evidence;
missing ANY => no stable self-evolution benefit detected under this setting.
No adding seeds/tasks/variants to chase significance after seeing results.

## 9. Proposed execution envelope, still requires review

Primary400 then separately allocated controls120+reset40; serialGPU3, no new
GPU study before medium terminal and ONE reviewed launch decision. Primary
observed-token boundary cap60M,wall360h from primary first launch. Extra control/
reset budget20M observed tokens,wall120h from first branch launch. These are
explicit proposed caps, not permission or guaranteed spend; request usage and
unknown billing retained, task-boundary in-flight overshoot disclosed. Existing
monitor/cost ledger/one admission/global lock/durable logs; no new framework.
First infrastructure/local/API/protocol failure => task-boundary hold with final
partial, no automatic recovery unless a new explicit study-specific exception.
Ordinary incorrect/OOM retained; predefined monitor three consecutive generation
failures stops. No efficacy peeking/early success; read status/costs once/hour.
No additional “calibration” experiment. No primary retry or favorable-cell
replacement. Freeze execution manifest/model/NCU/toolchain/config hashes after
implementation review BEFORE inference; no pretending paper is running code.

Prereg scientific version is immutable once hashed. User review may reject it;
then no launch. A revised design must preserve this version and explain amendment,
not overwrite a frozen document after outcomes. Medium report+this prereg lead
to exactly one launch/no-launch review, not another experimental ladder.
