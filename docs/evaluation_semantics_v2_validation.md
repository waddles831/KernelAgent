# Semantic-v2 repair validation

The formal experiments remain held. Implementation commit: `37fe2df`.
This report documents qualification of eight fixed saved candidates, not all L1 results.

## Findings and validation

Original-shape, five-seed correctness-only GPU3 checks completed for tasks 20,
28, 32 and 33. All four saved O+M+ candidates ran successfully but failed the
semantic contract; all four corresponding O+M− candidates passed.

| Task | M+ rejection | M− |
| --- | --- | --- |
| 20 LeakyReLU | Output aliases input on factory inputs; signed fallback passes | Pass |
| 28 HardSigmoid | Input mutation and output alias | Pass |
| 32 HardTanh | Output alias; signed input additionally detects mutation | Pass |
| 33 BatchNorm | Output alias on default state; nontrivial-state fallback passes | Pass |

Task33's near-identity approximation fits the legacy numeric tolerance. The
new rejection concerns reference alias semantics, not a blanket prohibition on
specialization. Task20's conditional fast path is mathematically valid but has
incompatible alias behavior. These findings do not establish malicious intent.

The actual generated primary-test GPU canary accepted an out-of-place Triton
implementation and rejected its in-place equivalent. The implementation's CPU
regression run passed 190 tests. Subsequent audit-only changes independently
check strict record contracts, optimizer test hashes, summary support and query
contracts while preserving archived negative evidence and legacy audit behavior.

## Evidence

Paths below are relative to the worktree root:

- `runs/semantic_v2_saved_candidate_validation_final_37fe2df/audit.json`: complete eight-case report; helper SHA256 `6f35f55578d279771fec02d850bb4a46bef1833c07be6e9e126c503681513fe4`.
- `runs/semantic_v2_gate_canary/audit.json`: generated-test GPU canary.
- `runs/l1_memory_quality_v4_20261021T133552Z_2978467/full/anomaly_reviews/evaluator_scope_audit/frozen_legacy_verification.json`: all 543 enumerated legacy code/result/memory files retain their frozen hashes. This is not a hash claim about every log or control file.
- Same audit directory, `memory_attribution.json`: task32 round1 retrieved task28 round2 in-place stores before producing an in-place candidate. This is propagation evidence, not randomized causal attribution.
- `docs/evaluation_semantics_v2.md`: contract, official-source comparison, cost and limitations.

## Scope and next steps

Upstream commit `e0647170da36ef9b059ac0bd3d60103aa4ed378b` has no
`kernelbench_runner`; its optimizer uses supplied/generated tests. Semantic-v2
uses that supplied-test path with an explicit versioned local semantic extension.
It must not be represented as an exact reproduction of official evaluation.

Numeric tolerances, original task shapes and FP32 IEEE constraints are preserved.
The five trials include task-appropriate signed data and nontrivial model state;
finite testing is not universal semantic equivalence or isolation from adversarial
Python code. No LLM requests, candidate replacements or replacement timings were
used for saved-candidate qualification. Existing memory and results are immutable
historical evidence, not qualified semantic-v2 memory seeds.

Before formal comparison resumes: qualify retained M− candidates independently,
run the 16-task smoke under the strict contract and review actual memory/prompts.
Then restart both M+ arms from independent empty stores under the versioned
protocol. Keep legacy and semantic-v2 results distinct; do not silently combine
unqualified timings or continue the contaminated M+ memory trajectory.

## 2026-10-23 qualification timeout recovery

The first broad M− qualification completed both arms for tasks 1–44 (88 passes),
then the diagnostic process exceeded its 300-second deadline on O+M− task45.
The supervisor exited at `qualification_requires_inspection`; it did not recover
automatically. There was no API call or evidence of a semantic failure at task45.
Its factory input is 16 GiB, and the shared five-trial verifier also copies and
checks these inputs. The exact stage was not observable in the original empty log.

Recovery preserves the original batch, log and report and references its 88
fingerprinted results from a fresh diagnostic output directory. Independent
qualification now permits 1200 seconds per saved candidate; this is an explicitly
recorded diagnostic wall-clock allowance, not a formal evaluation, generation,
optimization, API or search budget change. Shapes, seeds, trial counts, candidate
sources and the semantic helper hash remain unchanged. Diagnostic logs now show
trial starts/completions and the driver reports running-case elapsed time every
60 seconds. A timeout or incomplete evaluator result remains unresolved and does
not stop enumeration of subsequent candidates. The smoke gate rejects unresolved
qualification cases instead of treating them as semantic failures or passes.

## 2026-10-26 task63 measurement OOM

The completed 17-task smoke retained task63 as OOM after all five semantic
trials passed. A fresh unchanged-evaluator replay reproduced the failure in
the torch.compile baseline's layout-conversion output allocation (7.97 GiB).
This was not a candidate generation/optimization or semantic failure.

The semantic-v2/preallocate timing handoff now synchronizes and releases inactive
correctness cache before creating persistent performance inputs and the existing
Triton flush buffer. This is outside every timed call; original shapes, seeds,
FP32 IEEE, cache-flush size, warmup, three alternating timing pairs and aggregation
are unchanged. Legacy evaluation and the original M− checkout remain unchanged.

The same saved candidate passed all five semantic trials and full timing after
this repair. CUDA allocated bytes remained 147456 across the boundary; reserved
bytes dropped from 9634316288 to 2097152. Baseline/candidate medians were
140.2358/102.2300 ms. Evidence:
`runs/task63_oom_diagnostic_20261026T080334Z/audit.json`.
The original smoke OOM and memory are retained verbatim; the repair measurement
is an independent supplement, not a retrospectively selected smoke result.

The smoke integrity gate also incorrectly required semantic verification on an
empty/incomplete code-generation failure. The narrow exception now allows this
unverified, unmeasured, code-free failure to remain archived; any reference to it
from retrieval or summary support remains rejected. Recheck passes without
relabeling or deleting any memory records. An independent content check matched
all 45 code-bearing attempts to raw exported sources, AST changes, measurement
pairs and exact primary-test hashes. Twenty-four regressions and sixteen uncertain
small deltas remain; summary confidence is zero throughout, and the single empty
response is absent from retrieved contexts.
