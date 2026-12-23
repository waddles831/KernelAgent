# Actual compiler resource evidence, separate from causal interpretation

New optimization feedback identity:source-diff-resources-v2. Previously held
full prefixes remain under their frozen sources; never resume them into this
revision. No full release or model-effect claim is made by this change.

During the existing pre-timing execution probe, intercept Triton JIT launches and
record each observed kernel/compilation (including weight preprocessing). Restore
the hook before timing. No extra execution, model call or profiling sweep is
added. Autotune probe invocations can differ from the eventual timed trace; this
is explicitly labelled. Deduplicate repeated probe invocations, retain at most32
compilations with explicit truncation, and display at most8 rows in history.

Bind metadata to exact candidate source SHA256. Record allocated registers,
shared bytes, raw n_spills, warp/stage metadata and compiler hash where available.
Only interpret n_spills as per-thread local-memory32-bit words when CUDA backend
and installed driver source explicitly confirm LOCAL_SIZE_BYTES/4; retain source
hash/version. Otherwise interpreted bytes remain unknown. Footprint is not
dynamic spill traffic, instruction count, achieved occupancy or latency causality.
Missing parent resources are never invented. Non-Triton probes remain explicit.

Candidate resources propagate from benchmark subprocess to actual attempt,
short-term feedback and code_evidence in own-run memory records. M-off/on receive
the same short-term data. Fact-ID catalogs may quote those resources only with
matching candidate hash. Historical packets lacking these optional fields retain
their existing catalog and prompt; no old observations are rewritten. At present
this supplies optimizer-candidate evidence, not complete generation or parent
telemetry. A known-time parent may still lack compiler-resource observations.

37 focused tests passed: hooks restored on errors, timed calls excluded, all
observed kernels retained within cap, units unknown unless confirmed, source
mismatch rejected, exact fact quotations, optimizer history and legacy contracts.
These checks establish integration behavior, not beneficial reasoning.

Before any LLM intervention, validate the real Benchmark→subprocess→metadata→
history/fact chain on exactly two frozen task65 implementations (parent and
round1), idle GPU3, one subprocess each, warmup/repetition1ms,900s per subprocess,
2100s overall including idle wait. No retries, candidate edits or new correctness
certification; incidental timings are not speedup evidence. Compare captured
resources to archived compilation and check exact source hashes. Save under
`runs/compiler_resource_feedback_integration_20261103`. No full or model test
starts automatically after this functional check.

Actual integration completed normally for both frozen sources. Parent:one
observed kernel,1000 local bytes/thread; round1:two observed kernels,0 for weight
preprocessing and4984 for convolution. Source binding, returned Benchmark metadata,
history text and numeric fact catalogs checked. No new model calls or candidate
edits; incidental timings are not used as benefit evidence.

The extended local suite passed65 checks, including semantic selection and
distillation. A historical development trajectory's six exact consolidation
packets/18 hypotheses were revalidated unchanged through read_prior, preserving
old raw input/output references. This is backward artifact compatibility, not
recertification of historical runtime under the new protocol.

Compiler facts also appear in case-only context, independently of hypothesis
delivery, so a subsequent hypothesis ablation need not confuse extra measurement
visibility with mechanism reasoning. Displayed resource tables remain bounded
and source-bound; partial capture is labelled. Memory/model benefits remain
unproven, and the full campaign remains deliberately held.
