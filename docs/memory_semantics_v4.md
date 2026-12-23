# quality-v4: source-grounded, uncertainty-aware memory

The actual v3 full run's first three tasks exposed semantic defects after its
initial data-flow smoke passed. Its 3 task records, 9 optimization attempts and
5 measured regressions remain frozen diagnostic evidence. M+ stays held; M−
continues on the original checkout and requires no rerun for these changes.

## Changed contracts

1. **Proposals and implementation are separate.** Raw action text is retained
   as `proposed_action`, with a fixed-FP32 eligibility annotation. Retrieved
   `action` is derived only from actual parent/candidate source. For example,
   a TF32 proposal cannot become a successful TF32 lesson when the implementation
   actually changes IEEE autotune choices. Autotune choices are labeled as a
   search-space change, never as the runtime-selected winner.
2. **Useful source differences.** AST normalization removes comments and
   docstrings before diffing; computational/tiling/launch/configuration hunks
   are prioritized. Full raw source hashes and artifacts remain unchanged.
   Parse failures are negative evidence, not fabricated transformations.
   AST differences are source facts, not formal semantic equivalence proofs.
3. **Canonical bottleneck state.** `bottleneck-state-v2` classifies the resource
   closest to peak using the same 60% underutilization threshold: both below
   threshold means underutilized; otherwise the higher compute/memory percentage
   determines the primary. Aggregate memory throughput is preferred; if only
   DRAM is observed, that fallback is explicitly labeled. Missing primary metrics
   do not become zero. The LLM diagnosis and conflict flag remain recorded.
   A zero load-efficiency reading is preserved as a raw observation but is not
   used as proof of inefficient accesses without a valid traffic denominator.
4. **Underlying evidence deduplication.** A summary and its supporting attempt
   cannot occupy two context slots. Matching negative cases are still reserved
   where the budget permits. Logs identify only actually emitted evidence.
5. **No unsupported reliable-gain claims.** Deltas below 2% are marked
   `uncertain_small_delta`; larger single observations are still unconfirmed.
   The 2% cutoff is triage, not a significance test. Derived summaries are
   conditional implementation cases with confidence zero until independently
   audited repeated timing establishes reliability. Candidate outcomes and
   numeric measurements remain unchanged; regressions are never deleted.
6. **Round provenance.** Retrievals retain worker-local round coordinates and
   receive manager-global round/worker coordinates. The gate checks that each
   retrieval's state belongs to the same exported attempt.

v1/v2/v3 remain explicit legacy modes. Formal v4 M+ runs use a new named batch,
independent empty stores, ascending tasks1–100, one repeat, three optimization
rounds, fixed DeepSeek phase-v1 and the existing FP32/timing/search budgets.
No old M+ or validation store is imported.

## Evidence and launch gates

`replay_memory_semantics_v4.py` reads the frozen actual v3 data and creates a
separate disposable sandbox. Verified results on its nine optimization cases:

- one ineligible precision proposal stays archival and never enters prompts;
- six small deltas are labeled uncertain, zero reliable-gain claims;
- three primary-label conflicts are retained and normalized;
- all three task2 optimization queries now retrieve state-compatible evidence;
- emitted evidence has no duplicate underlying IDs; normalized diffs exclude
  the previously dominant descriptive docstrings.

This is source-data validation, not a new agent experiment or proof of benefit.
The original v3 files are untouched.

```bash
python -m scripts.replay_memory_semantics_v4 \
  --v3-batch /path/to/v3/full --output runs/new_semantic_audit
BASELINE_BATCH=/path/to/original_four_arm_template_batch \
  bash scripts/run_l1_memory_quality_v4.sh
```

The campaign repeats CPU/factory/state/content checks, reserves the currently
live M− GPU even across API waits/recovery batches, and waits for a free GPU.
A new disposable real-GPU smoke runs original-shape tasks1–3, three optimization
rounds, with saved starting candidates. Its gate checks code/state identities,
normalized bottleneck states, uncertainty labels, deduplication, exact prompt
delivery and global/local round linkage.

After that gate, the driver enters `awaiting_content_review`. Codex must inspect
the actual new prompt content and write `content_review.json` with `passed:true`,
the exact `audit_sha256` displayed in `phase.json`, and review findings. This is
an internal evidence check, not user approval. Full M+ cannot start from record
counts alone. A failed review keeps the campaign unlaunched. The smoke store
is never copied into formal stores.

The locator is `runs/active_memory_quality_v4.json`. The old v3 queue must not be
resumed; `memory_quality_hold.json` records its content failure. M− and its
60-second monitor continue independently. Routine Codex inspection stays 600s.
A newly positive benchmark remains a conditional observation until reliable
performance benefit is established by the final paired analysis or a dedicated
strategy confirmation study.

## v4r2 revision after the first actual v4 smoke

The 2026-10-21 smoke completed tasks1–3 and nine optimization attempts, but
content review rejected it. Long AST-unparsed autotune lines still crowded out
compute changes; signature-heavy excerpts obscured operations. Summary outcome
labels also bypassed negative-case slot reservation after evidence deduplication.
The original store, prompts and measurements remain diagnostic artifacts.

v4r2 keeps the 6000-character prompt budget. Zero-context diff hunks rank changed
compute/memory operations before configuration lists; long lines are explicitly
abbreviated. Excerpts show ranked normalized statements and line coordinates.
Input descriptors use compact complete JSON rather than cutting a descriptor in
half. Summary outcomes preserve negative evidence; small-delta summaries retain
uncertainty. Deduplication keys use full normalized differences rather than
truncated action descriptions or configuration facts alone. Evidence carries
`evidence_revision=v4r2`; the campaign commit identifies the revision. Legacy
v1/v2/v3 behavior and all original M-minus results are preserved.

The replay tool can inspect an archived actual v4 smoke with `--arm
quality_v4_smoke`. Replay remains a disposable content check, never a formal
memory seed or proof of runtime behavior. A fresh actual-prompt smoke is still
required before formal M-plus. Full M-plus launch now additionally requires
the current preserved M-minus arms to finish all 100 ordered tasks with healthy
exits and complete optimization where candidates were generated. Ordinary
incorrect/low-performance outcomes remain outcomes, not reasons to rerun.

## Expanded diagnostic smoke selection

The next fresh smoke uses the exact archived diagnostic plan's 16 task IDs:
`1,5,40,42,47,49,63,64,82,83,88,89,95,97,98,99`, in ascending order. This
covers 11 of the current 12 operator groups; standalone softmax is not in this
archived selection. The campaign records both covered and uncovered groups.
It pins original candidates from the canonical archived O-minus/M-minus
control prefix, records hashes, and fails on missing candidates rather than
generating substitutes. Its validation memory remains empty at start and is
never copied into either formal M-plus store.

CPU validation may run while M-minus runs. GPU validation now waits for the
current preserved M-minus conditions to finish and pass the completion audit,
so a new infrastructure stop cannot hand GPU3 to validation before recovery.
Content review of the expanded actual prompts is still required afterward.
