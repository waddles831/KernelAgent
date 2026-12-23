# Multi-target gate before any new full release

No single task, human source edit, richer metadata or functional smoke releases
full400. Task65 is retired from independent validation. The held partial full and
all previous mixed/negative evidence remain unchanged. This plan is prepared,
not launched, and cannot automatically release a full run.

Two source→target families fixed from task semantics before consulting target
performance:1→16 square GEMM to transposed-A GEMM (changed shape/reduction/layout),
54→59 standard Conv3d to asymmetric-input Conv3d (same channels/kernel/stride
semantics, changed actual factory geometry). Target59 factory tensor order must
be read from actual source/descriptors rather than dimension-name comments.
Unlike50→55, the Conv3d chain does not silently substitute an AlexNet-style
stride4/kernel11/Cin3 case for a stride1/kernel3/Cin64 case. These are prospective
mechanism opportunities, not claimed transfer gains. Targets16/59 were not used
for the65 mechanism tuning or its outcome-driven fixes. Historical full runs
exposed all100 tasks; no globally unseen claim.

Nine fresh trajectories:normal semantic+facts, random own history+facts, disabled
actual memory-off × seeds91042/92042/93042. Ascending[1,16,54,59], primary16/59,
sources1/54,36 total task executions. Own private initially-empty stores/caches;
no diagnostic memory, previous source solutions or shared starts imported.
All arms independently generate and optimize3 rounds, common four candidates/
search5, IEEE FP32, semantic-v3 five checks, explicit-state-v1, phase-v2 and
qualified deadlines/benchmark policy. Short-term compiler feedback shared across
arms. Each repetition shares hardware; order rotations normal/random/disabled
first across repeats. Endogenous histories estimate whole-policy effects, not
compute-matched ranking. Memory inference overhead reported explicitly.

Actual source utility, direct related-source exposure, hypothesis usage and
implementation are measured, not presumed from family labels. No excluding
weak-source trajectories or failed targets. Report opportunity strata separately
without redefining the primary outcome. No hardcoded loop rewrites, candidate
selection by desired speed, metadata retries, or source-bank prewarming.

Operational release screen (not universal/statistical proof): all planned primary
outcomes available/valid for paired performance; protocol/ownership audits pass;
normal correctness coverage not worse than either control; each repetition's
two-target geometric mean normal/control ratio>1.02 against both controls; each
family's median across repetitions>1.02 against both controls; related prior
experience physically delivered in at least2/3 normal repetitions per family.
An actual code/measurement mechanism review must support the interpretation.
No one favorable task/repeat can carry the release.2% is a conservative screening
threshold, not a significance test. Bootstrap timing/task samples do not become
independent model runs. Failure does not authorize extra seeds, replacement tasks
or repeated draws to seek a pass. Keep complete denominators and negative cases.

Estimated7–10m observed tokens based on prior task costs;36 full-budget executions
are more expensive than the12-call diagnostic but far below400 tasks. Set10m
observed-token stop at task boundaries, with in-flight overshoot/unreported
billing caveats. No further broad prerequisite factorial or repeated smoke.
Before launch, freeze source/config/problem hashes, verify all real prompts and
complete consolidation budget, shared cost-stop/transport handling and source
audits. Recent two API InternalServerError failures are retained; investigate
service/transport state without paying for replacement probe draws. Limit
technical recovery and preserve valid prefixes. No request is launched by the
preparer itself.

If this screen passes, inspect evidence and prepare the fresh unified full bundle
plus independent held-out assessment; never silently upgrade the old partial
full. If it fails, diagnose the fixed results before another version. This small
study cannot by itself establish broad self-evolution, and goal completion still
requires the original full four-arm1–100 and synthesis scope.

## Prelaunch transport and audit implementation

Opt-in first-server-error-hold-v1 is common to all9 configs and part of prefix
identity. The first5xx saves only status/call ID, holds further HTTP attempts
across all arms, and prevents retry of that server error. In-flight requests may
finish; unknown usage is retained. A master guard requests task-boundary hold and
disables automatic controller restart. Legacy configs without the option retain
their original retry policy. Existing non5xx timeout handling remains bounded;
three technical recoveries in an arm require inspection.

Actual M-off audit checks absence of namespace/owner, memory inference events,
delivery and ingestion, without constructing an artificial memory store. M-on
audits also recompute deterministic consolidation selection/omissions from its
own committed records. Real historical off prefix and completed on trajectory
were checked offline; incomplete historical coverage was not relabelled complete.
40 focused transport/control/budget tests passed. Actual new-target selector
prompts were constructed with old cases only in a separate preflight directory;
source1→16 and54→59 factory/source hashes and unknown-generation-loop state were
inspected, no old bank imported. Read-only authenticated models listing succeeded
with zero inference calls; it does not prove completions service health.

At target16 there is only one previous source task, so random history is not an
unrelated-task placebo. It can contain useful source1 experience. Interpret its
contrast as whole-policy selection/adaptation under own histories, not pure
relevant-versus-irrelevant knowledge. The conservative release screen is unchanged.
