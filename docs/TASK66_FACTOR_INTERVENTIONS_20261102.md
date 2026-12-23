# Preregistered task66 fixed-code factor study

This diagnostic uses GPU3 while the independent online memory-policy study uses
GPU0–2. It makes no model calls and never writes/promotes/imports runtime memory.
The case is the previously disclosed largest transfer gain; it is not an unbiased
population sample or a new held-out task.

The exact archived parent/full candidate differ in six executable source changes:
static_range→range for the reduction loop, BLOCK_N128→64, BLOCK_K64→32,
warps8→4, stages2→3, and factoring the integer index expression Di*Hi*Wi into
Di*HiWi. Applying all six to the parent must yield the full candidate's exact
Python AST (ignoring comments/formatting), otherwise preparation aborts.

Eight planned variants: each of the six single changes, the N/K tile pair, and
the exact archived full candidate. No new optimized candidate sampling occurs.
Three independent fresh-process paired sessions per variant, seeds31042/32042/
33042, with all eight variants in a deterministically shuffled order in each
block.24 sessions total. Each compares against the same parent using semantic-v3
five correctness trials per implementation and alternating3 timing samples,
IEEE FP32, explicit-state-v1 and preallocated benchmark cache. The within-process
samples are not independent sessions. Four idle checks before each process.

Manifest/source hashes and exact schedule are stored before measurement at
`runs/task66_factor_interventions_20261102/manifest.json`. All correctness,
timeout and performance failures remain outcomes without replacement. One failure
does not erase other planned measurements. No source namespace supplied to the
measurement tool: derivatives are diagnostic code, not agent experiences.

Report each factor's per-session ratio, full-combination effect and tile-pair
interaction against the parent. This is a targeted decomposition, not a complete
factorial design: it cannot identify every higher-order interaction. Timing can
attribute an implementation intervention under these conditions; it cannot prove
a physical register/occupancy mechanism or memory's causal contribution. Keep
negative/null effects, and do not import these results into online study memory.
