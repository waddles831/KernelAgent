# Frozen facts-memory holdout: negative and heterogeneous results

Batch: `runs/memory_facts_factorial_budget_v3_20261102`.
Completed 2026-11-03 06:25 UTC. All54 outcomes passed evaluation; all9 trajectory
conformance audits passed. Nine distinct initially-empty namespaces with no
inherited history; frozen runtime/config source hashes unchanged at review.
This does not prove reasoning, implementation attribution or memory benefit.

Primary targets11/60/89; accumulation1/17/50; three independent seeds
21042/22042/23042. Original ascending order and outcomes retained. Historically
all L1 tasks were exposed, so these are prospectively held out from development,
not globally unseen. No runtime tuning between development and holdout.

Ratios are control latency / facts_semantic latency, paired on task and repeat:

| Comparator | Repeat1 | Repeat2 | Repeat3 |
|---|---:|---:|---:|
| disabled delivery | .638239 | .929178 | 1.189047 |
| random history | .863836 | .762763 | 1.012527 |

All comparisons have3/3 jointly valid primary pairs. Repeat1/2 lose against both
controls; repeat3 improves against disabled and is near1 against random.
Task60 drives heterogeneity, while task89 repeat1 regresses by about1.52x versus
both controls. Do not pool only favorable tasks/repeats. Stable benefit and
self-evolution remain unproven; unified four-arm full100 has not started.

Actual evidence: batch `analysis/holdout_review/REPORT.md`, `inventory.json`,
`REVIEW.json`, `observed_cost.json`, `selected_regression_attempts.json`.
Reports bind analysis/inputs with SHA256. Adoption statements are model reports,
not proof of code changes or causality. This holdout does not include case-only
semantic and cannot identify the isolated hypothesis-delivery effect.

## Offline diagnosis completed without extra model calls

Inspect actual candidate attempts, not only returned worker best times. A worker
can return its incumbent after a slower valid candidate; equal top-k times do
not mean the model submitted identical code or no experiment occurred.

Development facts_semantic r01/task65: incumbent125.83ms; actual valid candidates
189.28/183.36/129.44ms. The parent diagnosis kept recommending more on-chip reuse.
Development r03/task65: incumbent227.74ms; actual valid candidates
4853.93/1833.62/1586.83ms, with recommendations to reduce register pressure and
raise occupancy. Holdout r01/task60: incumbent58.64ms; valid candidates
66.93/558.41/59.21ms, also targeting occupancy/resource pressure. These are
optimizer-internal timings, not final evaluator values.

Source inspection confirms recent attempts/reflections are passed through the
manager to the optimization prompt. Reused diagnosis describes the unchanged
parent; repeating it is not by itself stale-profile corruption. The evidence
supports a failure boundary for resource heuristics and adaptation to negative
feedback, not a demonstrated missing-history bug or a particular memory cause.
Task66 independent factors support collecting compiler local-memory footprint,
but do not establish task65 mediation or justify hardcoded tile recommendations.

## Costs and next scope

Holdout observed13,225,891 tokens, zero transport calls missing terminal events.
Development observed31,169,340 tokens includes four reused controls and47 missing
terminal events; excluded failed-v2 arm adds2,064,970 observed tokens. These are
usage observations, not a complete provider bill. All arms consolidated facts to
balance call opportunities; disabled delivery is not zero memory compute.

Next: use archived prompts/candidates to define the smallest justified repair,
with explicit evidence/uncertainty and resource feedback. Avoid another broad
factorial. Any new model experiment must state its question, budget and stopping
rules first. Then freeze and execute fresh unified O−M−/O−M+/O+M−/O+M+ full100,
preserving negative findings and version boundaries. No full-run release or
benefit claim is implied by this integrity review.
