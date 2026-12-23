# Fact-memory online component study: prospective protocol

Authoritative machine-readable plan/configs:
`runs/memory_facts_factorial_20261102/plan.json`. This preregistration precedes
every task execution in this study. It does not release the four full100 arms.

## Question and treatments

Can LLM-distilled conditional hypotheses improve subsequent task performance
beyond raw cases, and does semantic applicability selection help or hurt?
The three-task smoke establishes a working provenance/delivery pipeline, not
benefit:9 hypotheses stored,1 uniquely exposed7 times, no independent controls.

Development has a2×2 component design plus random-history and disabled controls:

| Arm | Hypotheses delivered | Selection |
|---|---|---|
| cases_rule | no | rule cases |
| facts_rule | yes | rule cases |
| cases_semantic | no | broad pool + LLM |
| facts_semantic | yes | broad pool + LLM |
| random_history | yes | random prior history |
| disabled | no | no retrieval delivery |

Every arm consolidates its own current-task evidence after task completion with
the same fact-distillation call budget. Case-only arms retain those artifacts for
cost balance but never read them into selector/executor context. Thus the main
facts/cases contrasts isolate enabling distilled-content delivery within each
selection policy; realized tokens/history can differ endogenously. Disabled is a
no-delivery control in this component study, not a claim of a process that never
reads/writes evidence. The future full M− arms will use actual memory-off.

Semantic selection also changes candidate generation and adds bounded model
inference. Its contrast estimates that policy component, not information-only
ranking at identical compute. Generation/search/optimization budgets remain equal;
all additional memory costs must be reported. Random history contains only its
own earlier cases/hypotheses and does not run the semantic selector.

## Trajectories and order

- Development:6 arms×3 independent seeds11042/12042/13042×tasks
  [1,14,17,50,57,65] ascending =108 executions. Primary tasks14/57/65;
  tasks1/17/50 accumulate history and remain in secondary results and costs.
- Each repeat uses GPU0/1/2 respectively, all A30; arm order rotates by0/2/4
  positions across repeats. No cache, source memory or initial kernel is shared.
- Holdout: facts_semantic/random_history/disabled×seeds21042/22042/23042×
  [1,11,17,50,60,89] ascending =54 executions. Primary11/60/89 selected by
  Python Random(20261102).sample from tasks2–100 excluding all16 previously used
  v5 development/transfer tasks. No performance-based selection. Task11 naturally
  precedes accumulation tasks17/50; no prewarming or reordering is permitted.
- Holdout is relative to this design's task-specific tuning. Historical old full
  runs exposed all100 tasks. Never call these globally unseen tasks.

Each arm/repeat/stage starts from its own empty private memory/cache, generates
independently and then optimizes for3 rounds. Same-task short-term feedback stays
available; cross-task retrieval sees only earlier tasks in the same trajectory.

## Fixed protocol

Use the reviewed smoke's model, FP32 IEEE, semantic-v3 five correctness trials,
explicit-state-v1, phase-v2 generation/optimization budgets, candidate count4,
search budget5 and beam2. Prompt budget16000 chars, maximum3 delivered cases.
New memory axes: mechanism-facts-v1 and semantic-applicability-v2 where enabled.
Semantic selection retains one case/source-task/transformation and at most one
negative boundary, including an explicit boundary when only negatives apply.

Source fact distillation: at most3 complementary hypotheses,24576 total output
tokens including low reasoning,240s per transport attempt,2 attempts/SDK0.
Selection: at most8 candidate cases,16384 total output tokens including low
reasoning,180s/attempt,2 attempts/SDK0. Same input bounds as reviewed implementation.
All-reject, abstention, invalid metadata and ordinary candidate failures are
outcomes, not grounds for replacement draws. Do not promote hypotheses as facts.

## Analyses and interpretation

Predeclared primary contrasts, per repeat on planned primary tasks:
facts_semantic/cases_semantic, facts_rule/cases_rule,
facts_semantic/facts_rule, cases_semantic/cases_rule,
facts_semantic/disabled, facts_semantic/random_history.
Holdout contrasts: facts_semantic/disabled and facts_semantic/random_history.
All are exploratory component estimates; no favorable contrast/task/repeat pooling
or uncorrected multiple-comparison significance claim.

Use paired control latency / treatment latency on joint-correctness-valid tasks.
Report planned/observed/valid/failed/missing denominators, per-repeat geometric
mean and median, >2% improve/regress counts. Separate primary and all-task results.
Do not infer unconditional benefit from a success-conditioned ratio, and do not
call a task bootstrap an independent LLM repeat.

Inspect source/hypothesis exposure, semantic rejection, reported adaptation,
actual diffs, failed/regressed candidates and incumbent retention. Source-ID
reports do not isolate hypothesis use: factorial removal supplies the component
contrast. Algorithmic mechanism claims still require controlled transformations
and independent measurement, including negative and null examples. Report costs
for every stage, auxiliary task, memory phase and failed call; expose missing
terminal usage, provider caching and local replay separately.

## Gates and stopping

Freeze source/templates/config hashes and actual control/prompt review before
development launch. Durable per-arm controllers handle only already-qualified
infrastructure recovery; ordinary outcomes never resample. A failed arm/repeat
is surfaced immediately while other healthy repeats retain progress.

Development finishes at an internal review gate binding exact reports/analysis
hashes. Holdout launches only after actual results/content/provenance review;
the gate is not preapproved and does not require asking the user again. Source
changes invalidate the frozen campaign; deliberate fixes require new versioned
preparation rather than silently mixing protocols. No automatic full launch.
