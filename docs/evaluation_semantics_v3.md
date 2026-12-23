# semantic-v3: finite-value coverage

This is an opt-in successor to semantic-v2, implemented in semantic_v3.py.
The v2 implementation and its hash remain unchanged. Old scores are immutable
v2 observations, not silently qualified v3 results. Original L1 shapes, layouts,
dtypes, constructor configuration, IEEE FP32, tolerances and timing remain fixed.
There are still five correctness trials (at least five required for v3).

Case selection uses AST operator calls, never task IDs. Factory trials remain;
eligible activations, convolution and normalization additionally use signed
inputs, and floating model state uses signed weights/bias with positive running
variance. Matmul sign transforms preserve zeros, symmetry and triangularity.
Probability/log loss tasks are not indiscriminately given negative values.
Cumulative product additionally uses unit factors, near-unit factors, and an
exact-power-of-two prefix/suffix (.25 then4 then1). These values expand beyond
the original uniform[0,1) factory distribution and are explicitly versioned.

All cases compare against the same-device reference via the v2 helper, retaining
input/state snapshots, output structure, metadata, alias checks and tolerances.
Candidate failures remain failures; there is no extra candidate resampling.
This improves finite coverage, not universal semantic equivalence. In particular,
CPU and CUDA cumprod can differ after underflow, and CUDA scan selection can vary
with shape; a compact diagnostic must not be presented as an original-shape run.

Generation tests, optimizer primary-test guards and final CLI select the same
versioned helper. Completion requires the new helper fingerprint and case list.
Memory records and summaries retain the actual contract; v3 queries exclude v2
evidence. A v2 source bank needs separate v3 qualification before future v3 use;
old validation must not be relabelled or used as a v3 end-to-end trial.
New runs write effective_protocols.json with separate protocol axes, normalized
timeouts, helper hash and bundle hash. V3 recovery refuses prefixes with missing
or conflicting protocol/arm/budget identity, before copying scores. Recovery
preparation records prefix_protocols.json. Legacy v2 recovery remains unchanged.

Validation: `runs/semantic_v3_validation_20261031/` contains CPU regressions,
actual shared generated-test negative control, final CLI positive/negative
controls, and original-shape frozen task90 checks. The v3 gate rejects a
zero-tail implementation that passed factory draws. Three formerly accepted
task90 implementations fail the prior original-shape mixed-factor diagnostic;
the newly shared helper separately confirms a failing O−M− and passing O+M+
control on that original shape. Compact-row diagnostics expose failures in all
four; these are recorded as compact diagnostics, not substituted formal scores.

The same directory contains three independent-process, same-A30 alternating
timing sessions each for frozen task80/83/85 candidates, with original-shape
correctness before every session. These are hardware repeats of saved kernels,
not independent LLM generations and not evidence that memory caused the gains.
