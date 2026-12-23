# Explicit evaluator repair: semantic-v2

The old M-minus and partial M-plus results remain immutable observations under
their recorded legacy protocol. The M-plus campaign is explicitly held; task35
was interrupted and is not a completed result. No automatic launcher may resume.

## Official-source alignment and scope

The upstream repository was inspected at commit
`e0647170da36ef9b059ac0bd3d60103aa4ed378b`:

- `triton_kernel_agent/worker.py` executes provided/generated verification tests.
- `triton_kernel_agent/templates/test_generation.j2` recommends random nonzero
  inputs and default `allclose` tolerances. Coverage depends on generated tests.
- `opt_worker_component/benchmarking/kernel_subprocess.py` assumes verification
  happened earlier, sets its reference baseline to eval mode and uses do_bench.
- Upstream does not include our `kernelbench_runner` final evaluation package.

The official blog describes verification followed by real hardware measurement:
https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/

Our FP32 IEEE, local original task shapes, phase-v1 budgets, reference compile
settings and cache/timing settings are explicit experiment constraints. They
must not be described as an unmodified reproduction of upstream defaults.
`semantic-v2` is an explicit extension of the supplied-test verification path,
not an upstream-defined evaluator or proof of universal semantic equivalence.

## Acceptance rules

1. Exact output structure, shape, dtype and device, plus the existing numeric
   tolerances (`rtol=atol=1e-3`). No implicit `None -> input` conversion.
2. Input values and metadata remain unchanged. Triton stores do not reliably
   update PyTorch version counters, so snapshots are compared by byte values.
3. Output alias relationships to inputs and model state must match the reference.
   Returning a reference-permitted view is allowed. Returning input storage for
   an out-of-place reference is rejected even when values happen to match.
4. Candidate model parameters/buffers remain unchanged in the eval-mode contract.
   A reference that itself mutates inputs/state requires an explicit task policy;
   this verifier fails closed rather than silently assigning one.
5. Shapes, FP32 IEEE and five correctness trials are retained. Trial1 uses the
   original factory; eligible activation tasks additionally use same-shape signed
   values (trial2), and stateful models additionally use nontrivial floating model
   state (trial3). Other trials use fresh factory seeds. No generic negative-input
   transform is applied to probabilities, logarithms or structured matrix tasks.
6. Supplemental input/state cases are recorded explicitly. They expand coverage;
   their result cannot overwrite legacy fixed-factory results or timings.

An exact fast path is not automatically invalid. It must still satisfy the
reference interface. In particular, task20's guarded identity is mathematically
valid for nonnegative inputs, but returning aliased input differs from the
out-of-place reference. A correct guarded implementation that produces an
independent output can pass. Task33's numeric identity approximation is accepted
by the legacy tolerance; its aliasing behavior is the concrete new rejection.
A copied unconditional identity is separately caught by nontrivial-state tests.

## One gate throughout the pipeline

`RunnerConfig.evaluation_protocol` defaults to `legacy` so old configs retain
explicit behavior. New configs can select `semantic-v2`; the runner propagates
this to generated tests, optimization verification and final evaluation. All
three call `kernelbench_runner.semantic_contract.validate_case`. The optimizer
fails closed if a strict run supplies an old primary verification test.

Correctness work is outside benchmark timing. Read-only saved-candidate
validation uses `evaluate_one --evaluation-protocol semantic-v2
--correctness-only`; it makes no LLM requests and reports no replacement speedup.
Host snapshots and chunked comparisons avoid allocating extra full-size GPU
copies. Validation costs and any timeouts are diagnostic costs, not discarded
candidate outcomes or evidence of a speedup.

## Memory eligibility

Strict query features require `verification_contract=semantic-v2`. Historical
records without that provenance remain archived but cannot enter strict prompts.
A favorable attempt must carry a successful semantic verification tag and the
primary-test hash. Derived summaries keep the verification contract. Explicitly
failed strict attempts remain negative counterexamples, with their failure
reason and contract displayed; they are not silently deleted.

The old memory is not cleaned or relabeled as validated. The documented task28
-> task32 propagation is preserved in its original retrieval logs. A future
formal M-plus run must use a new independently empty store and strict verification.

## Validation and remaining work

CPU regressions cover mutation hidden by correct outputs, alias-only identity,
legal reference views, dtype/None/state errors, signed activation cases,
nontrivial BN state, chunk boundaries, old-memory exclusion and retained failed
counterexamples. Original-shape GPU checks use fixed saved M+/M- candidates for
20/28/32/33 with identical five seeds and no generation or candidate selection.

Passing these finite checks closes the confirmed acceptance gaps; it does not
prove all candidates correct for every input, dtype, shape or state. Before a
new formal comparison, qualify retained M-minus candidates under the declared
new contract, define a separate provenance ledger, and review broader operator
coverage. Preserve valid old evidence rather than regenerating favorable samples.
