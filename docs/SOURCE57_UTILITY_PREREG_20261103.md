# Source utility gate before spending target LLM calls

Question: does the exact source57 implementation underlying the delivered r03
no-dot hypothesis reproducibly improve its exact parent? Same-family selection
alone is not enough. The original281.28→149.69ms observation selected this source,
so these are selected-case validation measurements, not independent task discovery.

Freeze source57 round3 candidate and its actual parent from development_r03
facts_semantic. No code edits, target answers, memory copies or model calls.
Measure both under semantic-v3 five correctness trials each, IEEE FP32 and
explicit-state-v1; preallocated cache; alternating three timing samples per
process; GPU3. Three fresh-process sessions, fixed seeds51042/52042/53042. Preserve
every failure.900s/session timeout, no retries or budget increase. Idle GPU wait
is not API spending; local monitoring remains60s. Batch:
`runs/source57_utility_20261103`, exact source/problem/runtime hashes in manifest.

Gate for calling it a reproducibly useful local source: all planned correctness
checks pass and parent/candidate median ratio>1.02 in all three sessions. This
is a conservative operational screening gate, not a population/significance claim
or proof that the no-dot mechanism alone caused the gain. Failure blocks positive
transfer claims from this source; do not select replacement seeds/candidates to
make the gate pass. Negative experience can still inform avoidance.

After this gate and compiler-feedback functional checks, a separate target
intervention may be preregistered with at most12 single-step LLM calls, fixed
task65 parent/own-history, no-memory/cases/cases+hypotheses, two repetitions and
two feedback states. It must isolate delivery from source selection and give
case/hypothesis arms the same underlying compiler measurements. These fixed-task
calls are diagnostic, not new online learning or an independent holdout. No call
is authorized automatically by the utility runner. Do not launch full400 before
bounded behavioral evidence and an actual review of what is learned.

## Completed source utility evidence

All3/3 sessions completed normally, distinct fresh process/session IDs; both
implementations passed the planned semantic-v3 checks. Parent/candidate median
ratios1.936982/1.941389/1.937793, geometric mean1.938720. Parent medians
280.18/280.20/280.29ms; candidate144.65/144.33/144.65ms. Actual correctness log,
source and result hashes rechecked by analyze_frozen_factor_pairs. Local screening
gate passed without retries or extra model calls. Utility review binds exact
analysis under batch `analysis/utility_review.json`.

This answers the user's prerequisite question for this particular chain: a
reproducibly useful earlier implementation exists. It does NOT establish that
the distilled no-dot explanation is causal, that the entire source algorithm
transports to asymmetric65, or that memory improves independently generated
target code. The target65 adaptations were slower despite this source utility,
so blaming absence of useful source experience would be incorrect for r03.
Source utility, mechanism validity and target adaptation remain separate claims.

Next bounded intervention should use the exact same task65 starting code and
fixed original own-past task57 evidence, remove semantic-selection proposals from
both cases/hypothesis contexts to prevent hidden hypothesis leakage, and vary
delivery (none/cases/cases+hypotheses). Contrast initial feedback with the same
parent after its first archived failed attempt, including exact compiled resource
evidence. Do not expose later target attempts. At most12 single-step model calls
(two feedback states×three contexts×two independent calls), with an explicit
transport/output/input/total usage budget before launch. This tests local
optimization/adaptation, not generation-stage effects or fresh online learning.
