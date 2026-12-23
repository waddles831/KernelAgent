> SUPERSEDED DESIGN HISTORY. The scientific paper spec is now frozen in
> [ACCUMULATIVE_PREREG_20261106.md](ACCUMULATIVE_PREREG_20261106.md), with hash manifest
> ACCUMULATIVE_PREREG_FREEZE_20261106.json. User selected strict80/20 with63/82/83
> included in prequential and diagnostic labels retained. Earlier77/20/3
> wording below is historical, not the active allocation. No launch authority.

# Active research objective: cumulative cross-task self-evolution

Status: user-directed replacement objective; DESIGN DRAFT, NOT LAUNCH AUTHORIZATION
OR A FROZEN PREREG. Supersedes the future four-arm one-seed L1 full400 objective.
Historical results and their frozen criteria remain intact. The currently live
stratified_medium_20261105 finishes unchanged as a mechanism diagnostic; it cannot
prove the new longitudinal objective and its O− partial result is not a verdict.

## Question and scope

Determine whether KernelAgent improves on unseen target tasks as its own relevant
source experience accumulates. Preserve null/negative evidence and accept a
bounded no-detected-benefit conclusion. Do not launch the old2×2 full matrix.
O+ with optimization AND NCU enabled in BOTH arms is the primary setting:
two matched trajectories, identical task order across arms AND seeds, two seeds,
L1 task pool100,400 TOTAL outcomes:77 blocked-prequential tasks plus20 permanently held-out targets plus3 diagnostics per arm/seed (388 primary,12 diagnostic). O− is optional separately budgeted ablation only, never the main proof.
No2×2 matrix. Across primary arms the only treatment difference is cross-task
memory access; task-local optimization history is retained in BOTH arms.
New longitudinal execution requires a complete prereg and opportunity map, plus
medium review. No extra online run authorized by this design document.

## Prospective order and opportunity map

Partition non-diagnostic97 tasks into four operator-family-stratified
prequential folds of20/19/19/19 and a disjoint permanent held-out set of20
split into H1..H4 of5.63/82/83 are diagnostic only, evaluated after H4. Freeze exact
IDs, roles, within-fold order, two seeds and all eligibility edges before NEW
outcomes. Every source→target edge must point backward in the frozen sequence
and state semantic, operator, shape and numerical-contract rationale. Label
opportunity by eligibility, not successful retrieval, adoption or observed speed.
Historical exposure to L1 tasks and already-seen outcomes must be disclosed:
these are prospectively frozen NEW-run hypotheses, not historically unseen tasks.
Never select an edge because an old or new memory candidate happened to win.

M+ accumulates only its own earlier completed FOLD experience; M− receives no cross-task
memory, with identical generation/verification/timing/candidate budget. Context
may condition every candidate; no independent candidate is replaced by a memory
slot. If memory is instead a separate candidate, both arms receive equal extra
slots, frozen before launch. Do not edit the running medium to implement this.

## Outcomes and mechanism evidence

Define paired advantage A=log(T_Mminus/T_Mplus): A>0 means M+ faster.
1. Report each prequential fold coverage and paired latency; fold1 baseline, folds2–4
   accumulation. Retain failures; never present correct-only latency as coverage.
2. Learning-curve slope: estimate increase of A with frozen cumulative eligible
   source exposure; specify model, family adjustment, seed aggregation and
   uncertainty before launch. A positive fitted point alone is insufficient.
3. Opportunity-stratified effect: compare eligible-source targets with frozen
   no-source targets; preserve denominators including failed/unused retrieval.
4. Trace retrieval→adoption→implementation→performance separately. Record
   eligible/delivered IDs, accept/reject, implementation fidelity, candidate
   correctness and final evaluator performance. Valid rejection is acceptable.
5. During evaluation of prequential fold k, memory is a read-only snapshot of
   folds1..k−1. No result from ANY task in fold k becomes visible to another
   task in the same fold. Commit the whole fold only after all outcomes in that fold are
   terminal, preserving unsuccessful outcomes under the frozen ingestion policy.
   Thus evaluation is held-out at its time; afterward it can become experience.
   Held-out20 outcomes/code/timings/feedback NEVER enter memory or later context.
   Hk uses the frozen own F1..Fk snapshot, immediately after Fk promotion;
   each held-out target is evaluated exactly ONCE, not repeated at four times.
   Verify actual ingestion/retrieval/context paths when implementing this policy.
   Current per-task continual ingestion is NOT equivalent to blocked ingestion.

Report per-slot and whole-policy evidence from current medium, but its slot
replacement strategy is separate from the proposed all-candidate context policy.

## Causal controls and interpretation

Prespecify shuffled-memory, wrong-task memory and equal-token irrelevant context
controls. Match candidate and token budgets; irrelevant context is not empty M−.
Control content cannot reveal target solutions or held-out outcomes. Freeze
permutations and task mappings before observations. Controls are real additional
trajectories/interventions, not offline relabelings of M+ outcomes.

At fold3 prespecify one reset/swap/shuffle intervention and an intact-memory
counterfactual on the SAME subsequent targets. Preserve originals. A before/after
change across different tasks alone is not causal evidence; it can reflect task
difficulty/order. Branch budget and independent seed handling must be explicit.
Do not conflate a single shuffled intervention with all three content controls.

A self-evolution claim requires increasing relevant-experience advantage under
O+ with NCU in both arms, above the descriptive null band,
opportunity concentration, loss of benefit under content controls, held-out
transfer and a causal response to intervention. Missing or inconclusive evidence
means not detected under this design, not that memory can never help. GMR alone
or a favorable selected subgroup does not replace these requirements.

## Adopted interleaved blocked-prequential design and exact budget

User split principle: family stratification, fixed split seed241109, same
assignment/order across arms AND run seeds, held-out NEVER feeds memory.
Concrete metadata-only proposal: ACCUMULATIVE_SPLIT_241109.json (same directory).
Diagnostic63/82/83 excluded from split; this choice is prospective for NEW runs,
not a removal from the currently frozen medium or its outcomes.

Sequence: F1(20)→H1(5)→F2(19)→H2(5)→F3(19)→H3(5)→F4(19)→H4(5)→D(3).
At Fk evaluation, read only completed F1..F(k−1); never same-fold earlier tasks.
Promote the whole Fk after all its outcomes are terminal, retaining failures
under frozen ingestion rules. Then Hk reads F1..Fk, giving cumulative source
counts20/39/58/77. Hk never promotes; none of its feedback reaches later F/H.
D evaluated last on the77-source snapshot, never promotes or seeds primary.
No task repeats per arm/seed; promotion adds no model/evaluation calls.

Budget: prequential77×2×2=308; held-out20×2×2=80; diagnostics3×2×2=12;
total400, of which388 primary outcomes. Do not label this400 primary or80/20.
All O+ with optimization AND NCU in both arms; same candidate/token budgets.
M− retains task-local optimization history but never reads cross-task memory.
Memory context conditions ALL candidates without replacing an independent slot.

Primary learning slope and opportunity effects use prequential77. Held-out
20 supplies four5-target paired GENERALIZATION time points, not an end-only
20-target evaluation and not a repeated-target longitudinal experiment. Raw H
latencies cannot be compared across times to prove learning because targets
differ. Report paired same-target M+/M− effects, family/opportunity composition
and the small denominators; adjust prospectively without claiming causal
isolation of memory growth from changing target difficulty. Diagnostic12
outcomes remain visible, excluded from primary slopes and held-out summaries.

Held-out allocation uses proportional quotas with at least1 per coarse family:
conv7,matmul3,activation/elementwise3,norm2,pooling1,reduction1,scan1,loss1,attention1.
At-least-one applies to all20, not to every Hk (9 families cannot fit5 slots).
Task97 is the only attention task and becomes held-out under this rule: there
is no same-family prequential source. Do not manufacture an opportunity edge.
The split manifest binds every task source hash and fixes exact arrays; family
labels are coarse stratification, NOT a semantic/shape opportunity map.
Historical outcomes were already observed; “before outcomes” here means before
NEW study outcomes. No performance files were used to choose this split.

Freeze one common task/fold/static assignment and within-fold order for BOTH
seeds and BOTH arms. Only sampling seed and measurement variability may differ
between M− seeds; do NOT vary task order to construct the null band. This
replaces the earlier cross-seed-order option. Balance family, shape and known
metadata difficulty across prequential folds before NEW outcomes. Disclose
historical task exposure. Same-order two-seed design does not identify order
robustness; do not claim that property. Paired effects and opportunity strata
mitigate task difficulty confounding but do not establish causality alone.

Use the two M− seed trajectories as an empty-cross-task-memory divergence band:
compare the SAME targets in the SAME order under identical optimization/NCU
settings. The exact log-latency band construction, aggregation level and gates
(primary slope, opportunity strata, static targets) must be frozen before
inference. Do not choose a favorable band definition after results. M+ signal
must exceed the preregistered band as well as meet other primary criteria. Two
M− trajectories supply one seed-pair contrast: a DESCRIPTIVE variability band,
not a calibrated confidence interval or significance test. Sampling differences
can propagate through task-local optimization; retain full trajectories. No
benefit inferred merely because an aggregate point falls outside a small band.
An optional stronger20-task null subset adds40 outcomes, only if explicitly
budgeted by reallocating elsewhere; it is NOT included in the400 total.

Eligibility map is per-seed and fold-aware: within-fold earlier tasks are NOT
eligible despite having lower task position. Held-out Hk targets can draw only from
the already completed F1..Fk tasks; H and diagnostics never supply sources. Bind semantic/operator/shape and numerical-contract
justifications and all graph edges before NEW inference. Historical L1 exposure
still disclosed; do not advertise these as historically unseen problems.

The400 total outcomes (388 primary,12 diagnostic) do not also fund shuffled/wrong/equal-token irrelevant
context controls or fold3 matched intervention branches. These remain required
for the strong claim and need explicit separate budget OR a prospectively
reallocated design that honestly reduces the 400 total allocation (388 primary plus12 diagnostic). Do not
pretend controls are covered by two arms, or dilute empty M− with random context.
O− ablation, if selected, has a SEPARATE preregistered allocation and is not
part of the primary proof. The optional additional null40 likewise requires
explicit allocation; neither is launched by this draft.

Before freezing: list exact task/fold/static assignments, both seeds/orders,
opportunity graph, all-candidate context treatment, snapshot ownership/promotion
rules, causal/control budget, failure/stopping handling, metric model and gates.
Power plan must specify minimum detectable effect, variance assumptions,
family/seed dependence, coverage handling and multiplicity.77 prequential tasks
may not identify5% benefit; two seeds do not create154 independent task families.
Accept null; no extra repeats to chase significance.

## Next allowed work

Finish current medium under its original gates and local04 amendment; report
whole-arm/null and slot opportunity cost without claiming longitudinal proof.
Implement the selected interleaved blocked-prequential specification on paper, resolve
intervention/control budgets and exact task assignments, then prepare
exact frozen new prereg. No new helper/framework/worktree/test tower or run now.
Old full400/repeats/held-out completion wording is retired as the goal; current
medium PASS would not automatically authorize either old full400 or the new study.
