# Transfer opportunity is distinct from policy population performance

## Acceptance criteria clarified 2026-11-04

Correct rejection is an intended capability, not a failure by definition. A
rejection alone does not demonstrate that the suggestion was useless: establish
its target applicability and available alternatives independently of the agent's
decision. Likewise, declared adoption is not executable use or measured benefit.

For a diagnostic of using useful experience, freeze the source, target, reference,
transfer operation and qualification evidence before the agent outcome. Include
both qualified positive opportunities and explicit semantic boundary cases.
Measure retrieval/delivery, actual implementation, correctness, retained target
performance and costs separately. A known source beating an untreated reference
does not imply it beats a fresh no-memory agent; that incremental comparison is
still required. A better independently generated candidate can justify rejection.
Keep all population outcomes in the eventual full100 comparison, including cases
with no useful prior experience; conditional diagnostics do not replace it.

The completed untreated calibration established an exact useful 1→2 option
(three ratios 1.071711/1.068852/1.068891), and an unchanged-code rank boundary
for 1→3, not impossibility of adaptation. The subsequent four-call archive-context
contrast found near-equal task2 retained gains (source/none 1.001156) and no task3
gain, despite valid outputs. Thus useful experience existed, but incremental
benefit from supplying its text remains unproved. These slots are exhausted.

User correctly raised task selection as a necessary design issue. Existing
development partially arranged related families, but prospective random holdout
did not ensure related previous experience for every primary target. These
designs answer different questions and must not be presented as equally strong
tests of learning from useful prior experience.

Actual facts_semantic exposure audit, all three repeats (generation / optimization):

| Target | Generation sources | Optimization sources | Interpretation |
|---|---|---|---|
| dev14 upper-triangular matmul | task1 in r1/r2; empty r3 | task1 all repeats | Related matmul, target-specific triangular constraints differ |
| dev57 square ConvTranspose2d | empty all repeats | task17 r1; empty r2;17/50 r3 | No earlier transposed-conv example; indirect transfer only |
| dev65 asymmetric ConvTranspose2d | task57 all repeats | empty r1;17/50 r2;57 r3 | Strong family-related opportunity at generation, phase dependent |
| holdout11 4D matmul | task1 all repeats | task1 all repeats | Related matmul with changed flattening/geometry |
| holdout60 asymmetric Conv3d | task50 all repeats | task50 all repeats | Conv2d→Conv3d; no earlier Conv3d case in the fixed trajectory |
| holdout89 cumsum | empty all repeats | empty all repeats | No direct normal-memory exposure; not a positive transfer opportunity |

Machine evidence: facts-factorial batch
`analysis/transfer_opportunity_review/coverage.json` binds18 target/repeat rows to
retrieval-log SHA256. Empty is actual absence of delivered cases, not a retrieval
failure invented to excuse a negative result. Source use includes validated own
namespace/past task restrictions from earlier audits.

In particular, task89 repeat1 regression versus disabled cannot be attributed to
direct hypothesis exposure: normal policy delivered none, as did disabled. It is
consistent with generation/search variability. The online-policy performance
comparison remains an observed outcome, but does not identify a harmful memory
mechanism. Do not silently drop89 or regrade old primary results. This is a
post-hoc explanation of power/attribution limits, not a favorable redefinition.

Task65 negative facts-versus-case semantic results remain relevant: generation
did have related57 experience in all facts repeats. Same-family is therefore not
sufficient to fix the negative evidence. A useful source must have an executable
transform, checked constraints and measured outcome; a generic operator label,
metric correlation or parent-relative gain alone does not prove transportability.
Negative cases can also be useful by preventing failed transformations.

Next diagnostic design must prospectively specify increasing source→target
families and the exact transferable mechanism, verify the source evidence and
target prerequisites, then separate useful source exposure, retrieval, hypothesis
delivery, actual implementation and measured gain. Possible task families include
1→6/11/14/17 matmul,50→62 Conv2d,54→60→66 Conv3d,57→65 ConvTranspose2d,33→34 norm.
These are mechanism candidates, not approved task picks or claimed transferable
gains. Geometry/layout/precision/stride/reduction differences can invalidate them.

Use a fixed, bounded related-task test to diagnose learning, plus prospectively
defined unrelated/no-source controls to check abstention and harm. Keep unbiased
full-population testing separate. Never select pairs by favorable observed target
speedup, import an archived solution into a new online memory, or claim same-start
archived-context interventions are fresh online learning/independent holdout.
Formal full100 remains ascending1–100 and eventually must cover all tasks.

## 2026-11-04 clarification: abstention and opportunity-conditioned capability

User reaffirmed that rejecting unusable experience is legitimate self-evolution.
The completed parent-relative probe's original FAILED_COVERAGE result remains
unchanged: no proposed adaptation meant its implementation question was untested.
This is not evidence that valid all-reject is an agent defect. Conversely, a
rejection alone does not establish that every useful partial adaptation is absent.

`scripts/review_transfer_opportunities.py` now rebinds15 historical paired sessions
and3 functional source-slot cases, without inference/GPU or old-result changes.
Output: `runs/transfer_opportunity_ledger_20261104/review.json`. It binds candidate,
reference, actual problem and condition hashes separately, semantic logs, seeds,
session identities and samples. Source57's local utility remains local: its
retired target65 is not reopened. Source54's case beats a poor source parent but
loses to the source final. Neither is proof of target utility.

The six exact54→59 measurements contain two positive contrasts (the SAME r02
source versus its initial and final target), four negative contrasts (r01/r03).
These are not six independent opportunities or learning repeats. Positive r02
is real development evidence but exposed/exhausted, not a fresh validation slot.
No unexhausted independent positive-target case has yet been established by this
ledger. All failure/boundary states remain; no extra draws are authorized.

Future evaluation must preregister two different denominators:

1. **Conditional capability:** establish opportunities independently of the agent
   decision, with an executable exact source-derived option tested against the
   actual target incumbent and semantic contract. Bind any permitted adapter
   rules before measuring; bespoke human target optimizations are diagnostic
   upper bounds, not proof that source information caused their value. Include
   positive, exact-program-negative/semantic-boundary and unknown cases. Assess
   whether eligible useful options are retrieved/delivered/implemented and whether
   harmful options are avoided; do not demand adoption in negative/unknown cases.
   Changed plans remain utility-unknown until measured, even if their source was
   useful. Exact-program failure cannot label all possible adaptations useless.
2. **Whole-policy effect:** preserve the fixed task/seed population, own initially
   empty histories, M-off controls and costs. Do not exclude no-opportunity,
   all-reject, failed or weak-source trajectories from the primary denominator.
   Separate opportunity-stratified descriptive results without redefining it.

Opportunity discovery/calibration must be outcome-complete and distinct from
independent validation. Do not pick only the successful candidates afterward,
feed utility labels/measurement answers into agent prompts, import a source bank
into fresh online stores, or claim global unseen tasks. Rejection correctness,
proposal novelty, implementation fidelity and measured benefit are separate
claims; uncertain labels stay uncertain. Existing gates are not retroactively
changed or regraded. Any new experiment requires a distinct prereg with fixed
slots and positive/negative/unknown handling before inference. This clarification
does not release the full400 or satisfy independent/heldout/mechanism evidence.
