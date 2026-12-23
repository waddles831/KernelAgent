# Explicit state and uniform deadline experiment revision

`explicit-state-v1` uses one invocation helper for primary correctness tests,
optimizer benchmarks, and final ModelNew evaluation. Runtime get_inputs() values
come first. Required positional arguments request a prefix of registered
parameters followed by buffers. Optional arguments and varargs do not request
state. Constructor scalars are task configuration, not extra runtime inputs.
Candidates must not discover state through GC, global/module scans, or frames;
the framework owns ModelNew. This source contract is not a security sandbox.

Completed evaluation JSON is written atomically. A child cleanup timeout can be
accepted only after checking complete successful semantic trials, exact source
hashes, protocol and precision, elapsed budget, and finite consistent timing
samples. Partial/stale payloads remain failures.

## Uniform phase-v2 limits

| Scope | Seconds |
| --- | ---: |
| Generation API call | 600 |
| Optimization API call | 600 |
| Refinement API call | 360 |
| Primary correctness test | 900 |
| Final evaluation | 1200 |
| Whole generation | 5400 |
| Whole optimization | 7200 |

Analysis/reflexion/test-generation limits, token budgets, SDK retry count (one),
four candidates, search budget five, three optimization rounds, original shapes,
five semantic trials, FP32 IEEE, and benchmark sampling remain unchanged.
phase-v1 remains supported for historical configurations.

## Validation and fresh formal run

The issue regression uses tasks 39,40,45,56,79,80,82,97, with O-M- and O+M+
arms. It replaces the old smoke selection. Task76 is a separate saved-source
negative control: missing channel writes must fail; no candidate hand repair is
used in formal results. GPU integration and forensic task39 completion evidence
are stored in runs/explicit_state_v1_canary_20261028.

The driver requires an actual source/prompt/memory content review bound to the
validation audit and content hashes before full launch. Ordinary candidate
failures are retained, not rerolled for speed or success. Confirmed infrastructure
timeouts use the existing durable flat controllers and preserve evidence.

After review, all four arms run tasks 1-100 in ascending order once, with the same
new limits and invocation/evaluation contracts. Both M+ stores start independently
empty. Formal response cache and memory are separate from validation and old runs.
Old results and their holds remain intact; they are not the new primary comparison.

## Exact successful NCU profile reuse

The profiler now caches successful nonempty profiles within its own instance.
The key includes exact candidate and task source hashes, task path, wrapper
template, visible GPU/runtime and protocol environment, NCU version/binary,
timeout, and launch settings. Changed code/context and failed profiles require
fresh NCU execution. No persistent or cross-arm profile cache is introduced.

Repeated calls (including candidate SOL followed by final-best reporting) return
a deep copy of the original metrics and record `cache_key` and `reused_from`
metadata. Correctness tests, timing samples, LLM calls and search budgets are
unchanged. This removes redundant reporting profiles; it does not remove all
profiling, or share worker profiles with the manager's next-round baseline.

Regression: tests/test_profile_reuse.py. Real GPU evidence:
runs/profile_reuse_canary_20261028/audit.json. The canary measures once, reuses
identical source under another artifact name, and verifies changed source invokes
NCU again. The formal four-arm run uses this revision uniformly. Ongoing issue
validation may span the revision; its data remain separate from formal results.

## Inner GPU-step limits and profiling completion repair (2026-10-30)

The optimizer's isolated candidate benchmark still had a literal 300-second
limit despite the configured 900-second test limit. It now reads
KERNELAGENT_TEST_TIMEOUT_S. The default NCU limit uses the same configured limit;
an explicitly supplied nondefault NCU limit still takes precedence. This is a
uniform infrastructure deadline repair; candidate/search/token budgets and
benchmark timing parameters are unchanged.

NCU subprocesses now own a process group. On timeout the whole owned group is
terminated before retry, preventing profiled Python descendants from retaining
GPU memory. Complete stdout/stderr are archived on nonzero exit and timeout,
with traceback tails in error messages. Previously only the first 500 characters
were shown, often hiding the actual exception.

Under fair comparison, missing profiling metrics cannot silently skip an
optimization round and still count as treatment completion. Malformed LLM
analysis with an existing profile remains an ordinary recorded failure; it must
not be rerolled as infrastructure. Historical task76 with three missing-profile
rounds is quarantined. Its initial candidate and the valid prefix remain intact.
The original underlying task76 runtime exception was truncated; allocation or
launch failure must not be asserted as independently proven from that log alone.
