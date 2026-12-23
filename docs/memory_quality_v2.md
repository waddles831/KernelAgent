# Memory quality-v2 protocol

Superseded before formal M+ launch by [quality-v3 state-conditioned retrieval](memory_state_v3.md).

This version changes the memory treatment, not the M− computation or evaluator.
Existing valid M− results remain controls. Both M+ arms restart from independent
empty stores under a new named protocol; no old M+ checkpoint is imported.
The running M− checkout remains isolated from this implementation.

## Evidence and retrieval

- Extended source-derived operator hints cover all 100 local L1 tasks, including
  transposed convolution, norms, scans, activations, attention and losses.
  Hints are not claims of a measured bottleneck. Generic elementwise/loss tags
  alone do not establish applicability.
- Before generation, an isolated CPU process executes trusted task factories
  under FakeTensorMode. It observes shape, dtype, stride, contiguous and
  channels-last flags, initialization inputs, model-state descriptors and
  scalar module parameters without materializing the large tensors or running
  forward. Descriptors are labeled `factory_observed`, not profiling evidence.
- The evaluator separately records actual effective GPU inputs. Memory stores
  both descriptors and their geometry comparison. Device placement is excluded
  from geometry comparison; dtype, shape and stride are retained.
- Project-verified programs carry a bounded actual wrapper/Triton excerpt,
  full-source SHA256 and source-derived implementation facts. Generation-only
  success records remain archival and are excluded from quality-v2 retrieval;
  they cannot masquerade as a measured optimization lesson.
- Each optimization attempt exports the exact post-refinement source, including
  failures and regressions, plus the input source and measured incumbent source.
  Stored evidence includes hashes and a bounded actual diff. Recommendations
  and reflexions remain interpretations. Optimizer-local gain is separated from
  final speedup versus torch.compile; source-diff parent and timing reference
  are identified separately.
- After each task, deterministic measured optimization evidence is consolidated
  into a derived strategy view, grouped by operator hints, environment,
  bottleneck and the concrete recommendation (not tags alone). Regressions and counterexamples are retained. Raw
  records stay immutable. O−M+ has no optimizer strategy summaries; its useful
  evidence is the project-verified implementation and final measurements.
- Retrieval excludes the current and future tasks. Ranking considers operator
  applicability, environment, bottleneck and matching observed input geometry.
  Different geometries require adaptation, not a promised transferable gain.
  Bounded prompt blocks carry real code/diffs, shape/layout context and evidence
  IDs. The exact emitted context and SHA256 are logged; omitted items are not
  falsely reported as used. Summary code is labeled as one exemplar.

Enable with `memory_protocol: "quality-v2"` and a fresh continual store. The
campaign fixes `memory_max_items` at the existing value and uses a 6000-character
memory budget. Generation/search parameters, DeepSeek phase-v1, FP32 IEEE,
correctness tolerances, benchmark cache policy and three optimization rounds
remain unchanged. Legacy configs default to v1.

## Validation and launching

CPU evidence audit:

```bash
CUDA_VISIBLE_DEVICES='' /data/root/venvs/kernelagent/bin/python3.10 \
  -m scripts.validate_memory_quality \
  --dataset /data/root/work/KernelBench/KernelBench/level1 \
  --output runs/memory_quality_cpu_audit \
  --archive-pilot /data/root/work/KernelAgent/runs/l1_2x2_pilot_v10_20261019T132505Z_1105401
```

Observed validation: 100/100 factories succeeded with nonempty operator hints;
16 archival tasks produced 48 measured optimization records, 16 verified code
records and 32 derived summaries. Two generation-query contexts contained
actual code. The archive is a disposable sandbox, not a new performance result
and never a formal memory seed. Lack of a relevant query match is valid.

The launch script first repeats the CPU audit, waits for an unreserved idle GPU,
then runs two original-shape GEMM tasks with three optimization rounds using
saved starting kernels and a new disposable memory store. This tests the real
optimizer source export, runtime metadata, ongoing consolidation and cross-task
prompt injection. `audit_memory_quality_run.py` must pass before formal M+ runs
can start. Neither smoke memory nor historical pilot memory is copied into them.
Poor performance is retained and does not fail the quality gate.

```bash
BASELINE_BATCH=/absolute/path/to/preserved_full_batch \
  bash scripts/run_l1_memory_quality_v2.sh
```

The two formal M+ arms use tasks1–100 ascending, one repeat, independent empty
stores and normal generation. The original shared ordered response cache is
preserved. A GPU reserved by the live M− runner stays reserved during its API
waits, even if nvidia-smi reports 0% utilization. Local monitoring remains 60s;
Codex routine inspection remains 600s. The prior scheduler is held and must not
be resumed because it still contains the old M+ queue.

`runs/active_memory_quality_v2.json` locates the campaign. Inspect its
`phase.json`, `gpu_smoke_audit.json`, and `full/` logs. Final analysis must join
preserved M− sources with the new M+ batch and disclose protocol lineage, GPU
validation overhead, discarded old M+ work and response-cache costs.

Passing evidence-quality gates does not establish a causal learning benefit.
That requires the completed paired performance analysis. The two-task GPU smoke
is a pipeline check, not coverage of all optimizer behaviors.
