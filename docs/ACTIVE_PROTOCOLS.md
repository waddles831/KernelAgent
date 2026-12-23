# Protocol identity and current experiments

Protocol names identify separate axes. A newer checkout does not upgrade an
already running experiment. The authoritative identity is its config.json,
effective_protocols.json (new runs), execution-point timeout reports and saved
evaluation fingerprints, not a directory suffix or the newest documentation.

| Artifact | Memory | Evaluator | Invocation | API phases |
| --- | --- | --- | --- | --- |
| Completed four-arm full 20261028T122744Z | off / quality-v4 | semantic-v2 | explicit-state-v1 | phase-v2 |
| memory_v5_ablation_v1 archived source diagnostics | quality-v5 | semantic-v2 | explicit-state-v1 | phase-v2 |
| semantic_v3_validation_20261031 | frozen candidates; no memory treatment | semantic-v3 diagnostics | explicit-state-v1 | no API calls |
| New isolated online small ablation | quality-v5; private empty run namespace | semantic-v3 | explicit-state-v1 | phase-v2 |

The evaluator implementation is fingerprinted. Memory retrieval checks exact
verification-contract compatibility; it cannot treat a v2 success as v3 evidence.
New v3 recovery also checks prefix protocol/arm/budget identity. Each future run
records its explicit bundle and hash. Old source-bank self-reports, scores and
raw memory remain unchanged, including invalid adoption reports.

The source diagnostics finished18 independent paired sessions and43 unique
exact-code/task v3 qualifications. Historical content review passed, but those
stores are NOT imported into new experiments. The old campaign remains held.
New normal/disabled/random policies each generate their own ascending history
from zero, with no shared source prewarming. Report schema2 separates trusted
exposure from model claims; private-run namespace identity is an independent
isolation axis. See `memory_run_isolation.md` for paths and recovery rules.

No full run is released. Old results, source histories, invalid adoption reports
and validation artifacts remain unchanged. V1–v4 memory, legacy evaluator and
shared-source documents are historical specifications. Do not combine evaluator
versions into one treatment or describe offline requalification as new online
generation. Actual configs and run manifests remain authoritative.
