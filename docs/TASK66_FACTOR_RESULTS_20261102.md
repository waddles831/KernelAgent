# Task66 factor results and compilation evidence

Authoritative artifacts:
`runs/task66_factor_interventions_20261102/analysis/MECHANISM_REPORT.md`,
`factor_analysis.json`, `factor_effects.png`/`.svg`, and actual launched compilation
artifacts under `compilation_capture/`. All24 planned fresh-process sessions
passed semantic-v3 and source/condition/seed/session/log checks. No model calls,
memory writes, source-bank imports or experience promotions occurred.

| Intervention | Parent / variant latency |
|---|---:|
| Dynamic reduction loop only |4.9345×|
| N tile128→64 only |2.9986×|
| K tile64→32 only |3.0837×|
| Warps8→4 only |0.2108×|
| Stages2→3 only |0.9995×|
| Factored index expression only |0.9997×|
| Both N/K tile changes |5.0791×|
| Exact archived full candidate |4.1327×|

The loop-only variant kept tile/warp/stage choices fixed, reduced allocated
registers255→128, eliminated Triton-reported local storage686→0 words/thread,
and reduced cubin size974688→252640 bytes. The warp-only variant allocated just
32 registers but increased local storage to7172 words/thread and cubin size to
2427616 bytes, with latency about4.74 times the parent. Thus lower allocated
register count is not sufficient evidence of relieved resource pressure.

Triton's n_spills comes from CUDA LOCAL_SIZE_BYTES divided by4 in this installed
driver. It is a per-thread local-memory footprint in32-bit words, not executed
spill instructions/traffic, and may include other local storage. Exact driver
source hash and raw captured field interpretation are preserved. PTX, LLVM IR,
Triton GPU IR, cubins and metadata came from actual invocations of all8 variants
plus parent, not from model explanations. Local-memory consequences and static
code footprint support a mechanism hypothesis, without separating their dynamic
contributions or claiming measured runtime occupancy/cache misses.

The N/K tile pair has80 registers, no local storage and16KiB shared memory. Its
5.0791× gain is below the product of the two single-tile gains (~9.25×), so the
effects interact. The full combination is not the fastest preregistered variant.
Without leave-one-out combinations, that difference cannot be assigned solely
to its additional warp/stage/loop changes. Near-null stage/index cases and all
negative effects remain in the report; no favorable variant resampling.

These are local implementation effects for a known selected gain case, not a
population estimate, a complete factorial or memory causality. They show why
generic lower-warp/lower-register recipes can fail. Compiler local-memory
telemetry is currently absent from the agent's direct diagnostics; any future
extension must be versioned after the frozen component/holdout study and before
the unified full arms, not silently patched into the active trajectories.

Analysis tooling: `scripts/analyze_frozen_factor_pairs.py` audits every planned
outcome; tests reject duplicate process identities and retain failures in coverage.
`scripts/capture_factor_compilation.py` captures real launched code.
`scripts/plot_factor_analysis.py` renders audited results in a separate analysis
venv, leaving the experimental Python environment intact. Plot package versions
are archived in analysis/plot_environment.txt. Plotting is optional; numeric
analysis and all raw evidence are available without plotting dependencies.
