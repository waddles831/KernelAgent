# Initial source slot: first fresh online functional validation

One new O−M+ trajectory, ascending KernelBench L1 tasks [1,2], seed200042,
GPU3. This tests wiring/ownership/budgets/selection, not incremental memory
benefit. These tasks were exposed in development and are not heldout. The
newly generated source has UNKNOWN target utility. No archive code, memory,
starting kernel, recovery prefix or previous response cache may seed this run.

Use timed-all-v1/initial-source-slot-v1, quality-v5 continual normal retrieval,
two candidate slots, search1, zero repairs, semantic-v3 five checks, FP32 IEEE,
explicit-state-v1, phase-v2, single-attempt-v1. Disable semantic selection,
distillation and optimizer source slots; no other paid memory helper. Actual
provider/endpoint/key-environment name comes unchanged from the original
full_o_minus_m_plus public config; no key value enters artifacts.

At most4 model calls (three if task1 produces a qualified source for task2),
four candidate verifications, four candidate evaluator processes, two final
evaluators, two CPU/FakeTensor metadata probes and two short GPU environment
probes. Failed/malformed candidates and tasks remain outcomes; no replacement,
retry, refinement, resumption, extra seed or favorable source selection.
Source code replaces the last existing slot; normal target verification and
timing choose acceptance. Correct rejection counts as legitimate behavior.

Every effective model request is saved and limited to120000 serialized input
bytes,65536 output tokens/600s. Before each paid call reserve serialized bytes
+ output cap +256 tokens against800000 observed-token capacity; unknown usage
holds, known over-reservation usage is preserved. This bounds admitted work,
not unknown provider billing/dollar cost. No SDK or outer HTTP retry.

Reserve the entire worst-case sequence before actions: initial GPU admission40s;
model4×620s; CPU probe2×90s; environment probe2×100s; verification4×370s;
candidate timing4×970s; final evaluation2×970s. Sum10200s against12000s batch
deadline. Every action additionally checks the full remaining ceiling. Underlying
generation stage5400s, correctness300s, evaluator900s, environment/CPU probes60s.
Unused capacity is not recycled. Compilation/autotuning stays within process
wall time; its isolated cost is unknown. Final evaluation is extra recorded work,
not hidden in the candidate measurement count.

Hold the existing global driver lock and an exclusive batch lock throughout.
Initial recorded GPU admission precedes any paid call. Before each GPU probe,
candidate verification/timing and final evaluator, wait a fixed5s then take one
recorded admission: GPU3 memory≤512MiB, utilization0, no compute PIDs. Reserve40s
for cooldown/two sequential15s queries/local overhead. This is not an atomic
snapshot or an exclusive hardware guarantee. Busy/error consumes the admission
and holds the study without another query/substitute GPU/process kill.

CPU metadata probes explicitly have CUDA_VISIBLE_DEVICES="" and receive no GPU
admission query. GPU/toolchain compatibility is read in a separate short process
that exits before later admission, preventing the generator host from retaining
a CUDA context. Parent runner retains its existing own-process-group cleanup;
no external process is stopped. Observation timeouts retain original handles.

Freeze all runtime/templates, this prereg, task sources, source public config,
package versions, exact generated config/control/plan hashes before launch.
The shared ledger is initialized once by the locked launcher, never recovered.
Check initial empty private memory/cache and no preexisting launch/hold/run/cache.
Any shared control failure, malformed evidence, unknown usage, timeout or memory
ingestion failure stops later actions. Retain every raw reply/error/negative.

After original driver termination, audit raw timed-generation artifacts,
controlled admissions/request/usage reservations and final task records. Manually
review actual code/source lineage and decisions. A functional coverage pass
requires two terminal task rows plus a qualified source entering task2 target
verification with zero repair; source selection/speed gain is not required.
If source coverage is absent, report failed coverage without another draw.
Integrity-consistent negative outcomes are valid evidence and never replaced.

Parent uses this session only. Once the original exec handle is confirmed live,
sleep1h, inspect that same handle; user input may interrupt. No short polling,
subagents/child LLM sessions, automatic restart or broader study follows.
Full400 and mechanism/ablation/independent-repeat/heldout requirements stay open;
full release remains HELD regardless of this functional result.
