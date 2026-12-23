# Bounded zero-LLM diagnostic of actual57→65 adaptation

User task-selection feedback refines the next question: source57 and target65
were related, and actual hypothesis exposure existed, so why did an adapted
implementation fail? This diagnostic does not select a favorable task or test
population benefit. Development r03 facts_semantic source57's no-dot candidate
improved its parent281.28→149.69ms internally; target65's same-family hypothesis
delivery was followed by valid but slower candidates4853.93/1833.62/1586.83ms
against its227.74ms parent. The source hypothesis's causal resource explanation
was unverified, and source/target geometry, loop structure and preprocessing differ.

Before execution, freeze exact parent and three attempted target65 candidates
from the original own-lineage evidence. Batch:
`runs/task65_archived_compilation_20261103/manifest.json`, source hashes bound.
Use existing `capture_factor_compilation.py` on idle GPU3, one invocation per
implementation (four total), one attempt, wall cap1800s including idle wait.
No model calls, memory imports/writes, new code edits or timing sweep. Do not
modify currently loaded full-study runtime sources while its last task finishes.

Capture actual invoked Triton register allocation, local-memory footprint field,
shared memory and PTX/IR/cubin. Triton n_spills on this environment is per-thread
local size in32-bit words, not dynamic spill traffic or instruction count. Compare
parent and candidates without treating fewer registers or higher occupancy as
proof of lower latency. All launch records must be retained, including weight
preprocessing. Metadata cannot establish dynamic causality or memory benefit.
Archived semantic/timing evidence remains separate; no new correctness or speedup
certification is implied. An exception/timeout is a retained diagnostic failure,
not grounds for unbounded retries or larger budgets.

After this zero-call step, preregister a small same-start/context intervention
only if it answers an unresolved question. Same-family source usefulness, target
prerequisites, actual exposure, implementation and performance are separate gates.
Full population testing remains held; the persistent four-arm objective remains.

## Actual results: four exact implementations captured

Capture completed normally; no new model calls, code changes or retries.
All six launched kernels including two preprocessing kernels were retained.
`capture/compilation_capture.json` and `analysis.json` bind source/IR/cubin hashes.
All launches used Triton3.5.1 on A30 GPU3; historical timing was GPU2 and is not
remeasured by this diagnostic.

| Main kernel | Registers/thread | Local words/thread | Local bytes/thread | Shared bytes | Archived internal ms |
|---|---:|---:|---:|---:|---:|
| parent |255|250|1000|98304|227.74|
| round1 |32|1246|4984|16384|4853.93|
| round2 |32|3408|13632|49152|1833.62|
| round3 |32|2804|11216|49152|1586.83|

The first two candidates additionally launch weight preprocessing kernels:
round1 registers27/local0/shared0; round2 registers14/local0/shared0. Do not
attribute full runtime to the main kernel alone.

This confirms a concrete observability gap: allocated registers32 can conceal
5–14KB per-thread local footprint, versus1KB for the parent. Thus interpreting
"fewer allocated registers" as demonstrated lower pressure is unsound. It does
not prove that local traffic alone caused the regression: loop ordering/unrolling,
tile geometry and preprocessing also changed, and local footprint is not dynamic
traffic. No monotonic relation between these four footprints and latency is claimed.
Source57's observed resource gain is therefore insufficient to predict65's
adaptation; target compilation must be checked rather than assuming transport.

The next justified agent change is to expose exact-source, all-launch compiler
resources in feedback and memory evidence, with unknowns and explicit units.
Capture outside timed regions using the already required execution probe, avoiding
new LLM calls or a profiling sweep. A small fixed same-start/context comparison
must test whether that evidence changes behavior; text changes alone cannot release
another full run. The formerly launched full remains an incomplete exploration.
