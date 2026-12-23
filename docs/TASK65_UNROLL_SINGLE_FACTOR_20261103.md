# One zero-LLM loop-unrolling intervention

After the bounded12-request probe ended (9 semantic passes,1 truncated invalid,
2 server failures retained), do not request replacement outputs. Observed useful
source57 uses ordinary spatial-kernel loops, whereas previously selected failed
task65 r03/round1 uses static_range(KH/KW). Exact-source compiler footprints also
diverged. Task66 earlier independent factors support this as a plausible resource
mechanism, but do not prove the65 case.

Question: does replacing only the two KH/KW static_range expressions with normal
range in that archived failed candidate improve its correctness-preserving runtime
and local-memory footprint? Fixed source was chosen before the12-call probe and
is not selected from its new target outputs. Preserve all other code, grid, tiles,
warps, precision and comments exactly; two expected replacements, AST checked.

Batch `runs/task65_unroll_single_factor_20261103`. One fresh process, seed71042,
GPU3 idle gate, semantic-v3 five trials for each implementation and three
alternating timing samples. Whole measurement cap900s, one attempt, no retries,
no candidate modifications after result. Capture candidate compiler resources
with an explicit pre-timing probe. Parent is the archived failed implementation,
not the original faster target incumbent; report this denominator clearly.
No model calls, memory writes/imports or promotion. This one-session selected
implementation intervention cannot establish population effects or LLM variability.
Use it to explain a concrete adaptation boundary, not to declare self-evolution
or release another full run. Retain failure if the edit is incorrect/unhelpful.
