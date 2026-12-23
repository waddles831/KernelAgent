# Private memory for each experimental run

Runtime memory is allocated, not selected from an existing library. A new
experiment creates `<run_dir>/memory` with mode0700 and a fresh UUID namespace.
There is no repository-global default memory directory. The legacy memory_dir
field cannot select retrieval input: its requested value is recorded, while the
actual path is allocated under the new run. Copying a config, including an old
namespace UUID, creates a new empty store unless this is an authorized recovery.
Snapshot/frozen memory is not accepted by the experiment runner.

The runner passes the allocated namespace and run directory in child-process
bindings. Generation and optimization require their payload to match those
bindings and the store ownership manifest before reading any records. Each
query, evidence record, summary, experience and repeat-verification entry is
tagged with its namespace. The extra record checks defend against corruption;
the primary isolation is independent creation and private runtime addressing.
Disabled retrieval returns before reading candidate records. It may still
collect its own run's history for accounting and diagnostics.

Recovery is not a new memory source. The controller resolves the actual run's
effective memory path, copies only committed-prefix tasks into an owned
checkpoint, and binds that checkpoint to one exact recovery destination. Group,
namespace and budget identity must agree. The new attempt gets its own directory
under the same lineage UUID; old artifacts remain unchanged. Derived summaries
are rebuilt and repeat-verification entries are retained only for retained
experience IDs. Foreign, future or uncommitted records cannot be inherited.
Copying a recovery config to a different output directory cannot consume that
checkpoint. Performance promotion also requires repeat evidence from the same
namespace, even if another run happened to produce identical code.

Short-term optimizer history is unchanged. Current-task candidates, errors,
profiles, reflexions and incumbent code continue through the normal optimizer
context. Only the long-term-store query excludes same/future tasks by default.

Historical stores and the separately qualified v3 source views remain offline
diagnostic artifacts. Offline audit tools have an explicit historical-read
option; the experimental generation/optimization entrypoints do not expose it.
The old shared-source campaign stays held and the driver rejects shared imports.

## Online small ablation

Each policy (normal/disabled/random), repeat and stage starts its own empty
memory. Auxiliary accumulation tasks1/17/33/50 and target tasks execute together
in ascending order; these are regenerated inside every trajectory, never copied
from the archived source runs. Task14 can see only its own earlier task1, not
later auxiliary tasks. Primary generation targets remain14/54/57/62/65/74.

The fixed-initial-code study remains a separately labelled conditional optimizer
study. It may use the same predefined initial CODE across policies for a seed,
but imports no memory; each optimizer accumulates its own history from zero.
It does not replace end-to-end generation evidence. Held-out transfer starts
separate new private online trajectories after development review.

Three policies × three repeats × three stages produce27 private run configs.
The planned execution counts are90 generation tasks, up to54 fixed-code optimizer
tasks and90 transfer tasks, including all auxiliary tasks. Per-task model/token,
candidate/search, three-round optimization, IEEE FP32 and measurement budgets
remain fixed. The extra auxiliary work is a real cost of independent histories
and must be reported. These histories are endogenous to each policy; this is an
online policy comparison, not a ranking-only comparison on one frozen corpus.
Full-L1 launch remains disabled.

## Adoption reporting

The historical21 invalid reports and1 missing report all occurred with empty
current retrieval. Fifteen cited local/invented labels and six cited stale
generation IDs. Their original records remain unchanged. Report schema2 logs
trusted current exposure separately from the model's declaration. Empty current
retrieval is not_applicable; it neither demands JSON nor counts as successful
model adoption. Raw missing/invalid declarations are still archived.

Nonempty retrieval requests one JSON comment inside Python code, exact current
IDs, a disposition per ID, reasons, planned edits and checked/unknown conditions.
Local optimization feedback remains usable but is not a cross-task source ID.
Only the prompt copy omits stale parent report comments; candidate/evidence
files and program AST remain unchanged. Retrieval failures cannot reuse the
previous round's delivery. Query UUIDs and prompt hashes bind the audit envelope
without putting random UUIDs into prompt/cache keys. The manager attaches the
global round/worker identity while retaining worker-local round identity.
Invalid metadata never triggers an extra model request or candidate resampling.


## Pausing and continuing blocked automatic learning

The existing runner supports clean in-place continuation at a COMPLETE F fold
or contiguous H block boundary. Both M+ (including mechanism-facts-v1 automatic
distillation) and blocked memory-off controls use the same operational interface:

```bash
python -m kernelbench_runner.cli --config CONFIG.json --pause-after-task-id BLOCK_LAST_TASK
python -m kernelbench_runner.cli --config RUN_DIR/resume_config.json --pause-after-task-id NEXT_BLOCK_LAST_TASK
```

Omit the second pause option to finish the remaining trajectory. A successful
pause writes `checkpoints/NNN.json`, `checkpoint_state.json` and a runnable
`resume_config.json`; the existing monitor reports `paused_at_block_boundary`.
The original scientific config, task sequence, namespace, memory, distillation,
results, provider-event logs, caches and first-run timestamp remain in the SAME
run directory. Completed tasks are skipped, not regenerated, evaluated or
re-ingested. New fold evidence is still invisible until the entire fold commits;
H outcomes never enter memory. Prior snapshot bindings retain their indices.

A trajectory lock prevents simultaneous runners. Before any new task, resume
checks evidence/accounting hashes, runtime/dependency/problem hashes, original
configuration, completed source membership and saved distillation provenance.
Unknown usage remains unknown. Existing response-cache entries cannot change;
new entries from explicitly paired arms may be added. Campaign token/deadline
controllers must continue the SAME cumulative ledger and original deadline;
continuation does not authorize a new budget or reset the first-run timestamp.
An extant campaign stop file still blocks the next task.

This supports planned block pauses, not reconstruction of a lost half-fold
staging buffer. Missing, changed or incomplete state is rejected. Legacy
cross-directory recovery restrictions remain intact, and old terminal studies
without this checkpoint are not silently resumed. This is runner capability,
not authorization to launch the primary experiment or evidence of memory benefit.
