# quality-v3: state-conditioned optimization memory

The actual three-task full-run content audit found unresolved semantic issues.
This protocol is held and superseded by [quality-v4](memory_semantics_v4.md).

This supersedes quality-v2 before either formal M+ arm started. The paused v2
campaign and old stores remain evidence, not seeds. M− keeps its original code,
generation budgets and evaluation protocol; its valid results need no rerun.

Generation and optimization now have distinct retrieval contracts:

| Phase | Query | Eligible evidence | Role of operator/shape |
|---|---|---|---|
| Generation | Source hints plus observed factory descriptors, no invented profile | Earlier verified programs and applicable evidence | Main applicability signal |
| Optimization | Profile-grounded pre-action bottleneck state | Earlier optimization attempts and state-conditioned strategy summaries | Applicability annotation and tie breaker, not a substitute for state matching |

## State and matching

`kernel_memory/state.py` defines `bottleneck-state-v1`. Each pre-action state
includes the diagnosed primary category, NCU numeric features, derived secondary
signals, full diagnosis interpretations, metric-name provenance, profile scope,
input-source SHA256 and a stable state bucket ID. Features cover compute/DRAM
throughput, occupancy, load efficiency, cache hit rates, scoreboard/barrier
stalls, tensor activity and register count. Missing/nonfinite metrics stay
unknown. Derived signals use explicit documented code thresholds; they are
matching heuristics, not measured causal explanations.

Optimization matches require compatible hardware/toolchain, a known equal
primary bottleneck, at least two shared numeric metrics, numeric similarity at
least 0.70 and combined similarity at least 0.72. Numeric similarity uses
normalized absolute differences (percentages /100; register count /256).
The combined score is 0.65 numeric similarity + 0.35 secondary-signal Jaccard
when secondary evidence exists. Two nonempty but disjoint secondary signatures
are rejected. State similarity ranks first; code/evidence quality and task
similarity break ties. Similar operators with mismatching states are rejected.
When profiling is absent, insufficient, or multiple kernels lack attribution,
optimization retrieval returns no state experience rather than guessing from
operator labels. Raw multi-kernel data are not mislabeled end-to-end metrics.

Matching crosses operator families and includes failures and regressions. With
at least two item slots, a matching negative attempt is reserved when available;
prompt-budget selection preserves that counterexample. Error messages are
negative evidence, never a measured speedup. The default maximum is three
retrieved candidates, with an actual 6000-character prompt budget; fewer complete
blocks may fit. Logs list only emitted entries, state match details, outcomes,
exact prompt hash, query state and exclusion counts.

Each attempt exports its *pre-action* state before generating a candidate,
including failed generation/verification. A post-action state is recorded only
when candidate profiling exists; its primary category is explicitly roofline-
derived rather than a new LLM diagnosis. The source diff, before-state source
and measured-incumbent timing reference have independent hashes. Strategies
aggregate by pre-action state bucket and concrete recommendation, permitting
cross-operator lessons without merging unrelated states. They retain positive,
negative and regression evidence with immutable raw references.

This implements bottleneck-conditioned experience retrieval inspired by
[KernelBlaster §3](https://arxiv.org/html/2602.14293v1#S3). It does not reproduce
its learned semantic state selector, weighted policy exploration or textual
policy-gradient updates. The matcher is explicit and deterministic. KernelAgent
still uses its existing greedy optimizer and three-round budget.

## Checks and launch

Ten state tests cover wrong-bottleneck rejection, cross-operator negative
transfer evidence, secondary-pattern mismatch, absent/ambiguous profiles,
state-first ranking, prompt-budget counterexamples, generation separation,
state-conditioned consolidation, and the actual optimizer-to-retrieval export
path with a controlled generation failure.

An offline audit of 79 saved real NCU reports extracted 79 valid states and
found cross-task matches. It never seeds a formal memory store or counts as
fresh performance evidence:

```bash
python -m scripts.validate_bottleneck_state \
  --profile-root /path/to/pilot/experiments/r01_o_plus_m_plus/logs \
  --output runs/state_audit.json
```

Launch the successor campaign from the isolated memory checkout:

```bash
BASELINE_BATCH=/path/to/preserved_M_minus_batch \
  bash scripts/run_l1_memory_quality_v3.sh
```

The driver repeats factory/content and saved-state audits, then waits for a GPU
not reserved by the live M− runner. A fresh two-task, three-round GPU smoke must
prove pre-action source identity, state-conditioned retrieval without operator
fallback, real input descriptors and delivery into saved optimizer prompts.
Only then may two fresh M+ stores run tasks1–100 ascending, one repeat. This
small smoke does not prove full coverage or learning benefit. Local monitoring
stays at 60 seconds; Codex routine inspection stays at 600 seconds.

The locator is `runs/active_memory_quality_v3.json`. The old v2 shell filename is
an explicit compatibility alias to v3. Do not resume the held original scheduler,
which still contains the superseded M+ queue. Final analysis combines preserved
M− sources with v3 M+ results and explicitly discloses protocol lineage and
validation/recovery costs.
