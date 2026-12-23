# Common draws for corresponding generation candidates

The user's original noise-control requirement remains authoritative: when M− and
M+ have the same actual request at the same sample position, use the same model
response. Distinct candidate positions and independent repeats remain separate
draws, even when DeepSeek removes temperature from its effective parameters.
Independently sampled responses can coincidentally contain identical code; that
is a valid outcome and must not be replaced.

## Configuration and scope

This opt-in applies to timed-all initial generation and its correctness refinement.
Each arm retains its private `response_cache_dir` and private owned memory. Add a
common `generation_pair_cache_dir` plus `generation_pair_id` identifying one
replicate. Both fields are required together, with a safe ID, timed-all and the
attested official DeepSeek single-attempt transport. Prefix identity includes
protocol, resolved shared root and replicate ID; defaults preserve old identities.

Sample position is replicate/task/slot/phase/draw-index. The cache key additionally
binds actual endpoint/provider/model and the entire effective API request. Thus
corresponding unchanged requests across arms share a response; true memory/context
or parameter changes get a new response. Different task, slot, refinement attempt
or repeat cannot collapse merely because messages match. An empty owned memory
produces no context, so the initial no-memory generation prompt matches M−.

`validate_memory_pair_group` checks a prospective two- or four-arm generation
cohort: same shared root/replicate, dataset/tasks/seed, sampling/verification/timing
budgets and model policy; each O stratum has M−/M+ on the same GPU. It does not
certify pairing of later O+ optimization/diagnosis/reflection workers. Those need
separate integration before claiming fully paired four-arm evaluation. No old
full config or completed experiment is silently modified or relaunched.

## Provenance and failure behavior

`paired_generation_cache` serializes each sample using a nonblocking lock. Arms
must be scheduled sequentially for corresponding samples. Before a producer call,
reserve an exclusive attempt marker. A failed/unknown/interrupted producer cannot
be replaced by another arm. If a cache entry or origin is missing, busy or changed,
stop before a new call; no polling, automatic repair, resample or favorable fallback.
Empty/malformed/truncated replies with valid usage remain sampled outcomes.

After a response, retain the exact original request SHA, cached response SHA,
completed attempt SHA, original cache-miss event and raw HTTP events/call ID.
A consumer verifies these against live saved files before reading the response
and after the cache lookup. Its own event must be a matching cache hit; there
must be no new local HTTP events for that response. The raw timed-generation
auditor binds these producer files separately and verifies replicate/task/slot/
phase/draw identity. Common model replay is experimental noise control, not
imported M+ memory or a `qualified_memory_source` execution.

## What remains to validate

Local tests use the real provider parameter builder and replay implementation,
with stubbed transport and explicitly synthetic measurement fixtures. They verify
cross-arm corresponding code equality, distinct candidate draws, context changes,
independent repeats/tasks, empty-memory prompt equality, failed/corrupt/busy origins,
and complete producer/consumer artifact audits. They are not a new paired GPU
experiment, heldout result or memory-benefit estimate.

Pairing guarantees corresponding model responses, not identical final selected
programs: independent GPU timing noise can still change a lowest-latency winner,
and later changed diagnoses/history make genuinely different requests. Record
candidate hashes and residual selection noise; independent repeats remain needed.

Cost must distinguish logical sampled-response usage from actual new HTTP work.
Replayed usage/elapsed time belongs to the original draw. Do not count a consumer's
cache hit as an extra paid call or claim its short lookup time as memory saving.
The artifact audit reports completed model records' new local HTTP starts and
paired replay counts separately. Budget ledgers conservatively charge logical
response usage; dollar billing, isolated compile/autotune cost and full policy cost
remain separate. Future cost experiments also need fresh per-arm compiler caches
so producer ordering cannot create an artificial warm-cache advantage.

Any next paired study must be preregistered prospectively with a fresh common draw
store, fresh private memory/cache per arm, explicit budgets, origin preservation,
admissions and group validation. Independent repeats need new replicate IDs/stores.
Do not append an M− outcome to the completed one-arm functional run to turn its
~2.1% comparison against one fresh candidate into a paired effect. Its frozen
source, evidence and conclusions remain unchanged. Full400 remains HELD.
