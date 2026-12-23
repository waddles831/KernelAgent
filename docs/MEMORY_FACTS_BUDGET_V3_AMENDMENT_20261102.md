# Prospective semantic-budget v3 amendment

This amends the component study, not the historical evidence. Original failed
batch remains held at `runs/memory_facts_factorial_20261102`. New authoritative
plan: `runs/memory_facts_factorial_budget_v3_20261102/plan.json`.

Confirmed defect: v2 checked a target/candidate fragment before adding the fact
catalog and full prompt. Four task50/65 optimization requests failed before any
selector API call. Exact saved-input reconstruction measured124498/124287/
124287/125752 chars against120000. It was a program-budget error, not a poor
performance outcome or genuine foreign namespace. Null exposure after failure
caused the accompanying namespace audit issue. All original results retained.

V3 measures the actual complete prompt, removes only whole trailing candidates,
and records omitted source IDs. The same four inputs now fit at103134/102923/
102923/107720 chars without truncating target facts or prerequisites. If even a
target/one-case combination cannot fit, an explicit zero-API-call empty-delivery
outcome retains namespace/provenance. No input/output budgets, model, precision,
search or optimization budgets increased. Old v1/v2 prompt/audit behavior remains
available; the old successful smoke still audits passed and failed v2 arm still
fails, so this does not regrade history as success.

## Evidence reuse and new executions

Four completed semantic-off controls are retained as their original observations:
r01 cases_rule, r01 facts_rule, r03 random_history, r03 disabled. Each has6 tasks,
passed original and fresh provenance audits, and is hash-bound by config, results
and memory artifacts. Source review confirms generator, optimizer, evaluator,
fact distiller, adoption/cache and timeout policy unchanged. The runtime changes
are the semantic module, a v3 config enum and v3 dispatch in the semantic-enabled
branch. Those branches never run in the retained controls.

These24 outcomes count once, not as fresh repeats. No memory/cache is copied
into another trajectory. All semantic arms in the new primary dataset use v3
with own fresh empty memory/cache and the original planned seeds/tasks. The old
r02 cases_semantic six-task trajectory is kept separately as technical failure,
excluded from v3 treatment effects and included in true total cost.

Development still has108 planned outcomes;84 require new execution. Holdout
remains the same54 outcomes (IDs11/60/89; seeds unchanged), gated on actual
development review. Primary contrasts, auxiliary tasks and all162 planned
denominators remain unchanged. Added failed-v2 cost is explicit, never hidden.

## Comparability limits

Retained controls have their original frozen source bundle and run dates. Report
that provenance and the temporal repair boundary. Knowledge-delivery contrasts
are period-matched: the r01 rule facts/cases pair is retained together, other
rule pairs are new, and all semantic facts/cases pairs are new. Generic semantic
versus rule or full-policy versus disabled/random comparisons may mix periods.
Predeclared sensitivity reports per-repeat pairs without retained rows, with its
reduced denominator; never choose a sensitivity analysis by outcome or count
retained data as extra independent observations.

The final four full100 arms still require a single frozen unified runtime bundle
and fresh runs. This component evidence reuse does not satisfy that requirement.
