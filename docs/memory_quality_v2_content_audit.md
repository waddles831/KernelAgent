# Content audit of quality-v2 memory

Audited real prompt contexts from the 16-task archival replay, not just JSON
validity or record counts. Replay artifacts are under
`runs/memory_v2_validation_v4`; they are disposable validation data.

Findings that required changes:

1. A `block_size+num_warps+...` summary merged different recommendations. This
   associated a candidate's measured effect with the wrong text. Consolidation
   now separates concrete recommendations, even when lexical tags are equal.
2. The bounded prompt could reserve all space for metadata and still print an
   empty code heading. Prompt allocation now reduces the number of items and
   reserves useful code space; logged retrievals match emitted blocks exactly.
3. Whole-function prefixes often showed asserts instead of computation. Excerpts
   now select actual tiling, load/store/dot and launch lines, explicitly labeled
   incomplete source excerpts, backed by the full-source hash.
4. Dense Conv2d task63 occupied depthwise Conv2d task83 retrieval. Factory
   `groups`, `in_channels` and `out_channels` now establish a depthwise hint;
   generation retrieval excludes dense/depthwise mismatches. A measured shared
   bottleneck may still support a narrowly labeled optimization hypothesis.
5. Historical summaries without exact candidate code cannot establish which
   transformation was implemented. They remain in the archive but are not
   served as quality-v2 strategy summaries. Historical best sources are recovered
   only when an already-established candidate SHA256 matches exactly. New
   optimizer exports provide exact code for each attempt, including failures.
6. Fake factory models now use the evaluator's FP32/eval setting so stored module
   metadata does not incorrectly describe training mode as the test condition.

Concrete useful evidence after correction:

- Task83 can see task82's depthwise-convolution record: `groups=64`, input
  `[16,64,512,512]`, contiguous stride, 3x3 kernel initialization, actual
  `BLOCK_H=8`, `BLOCK_W=128`, `num_warps=8`, and the code's launch geometry.
  Its earlier candidate measured approximately 1.024x versus its incumbent.
  This is a specific implementation hypothesis with provenance, not proof
  that increasing a tile caused an improvement or that a 3x1 target will gain.
- Task49 sees task47's dim1 reduction on `[128,4096,4095]`, with explicit strides,
  launch/tiling facts and final-vs-baseline measurements. The source is sum and
  the target is max: tiling/coalescing may transfer, arithmetic must be adapted.
  Matching geometry is never labeled as matching computation.
- Task82 has no earlier depthwise peer in this pilot. An empty generation
  context is preferable to presenting dense convolution as a matching solution.

The review proves that selected records convey verifiable, specific source
facts and conditional ideas. It does not prove the agent consumes the ideas
correctly or that memory improves speed. The real-GPU smoke verifies export,
real input descriptors and prompt delivery; paired full results assess benefit.
Both M+ full stores must still start empty, without these archival records.
