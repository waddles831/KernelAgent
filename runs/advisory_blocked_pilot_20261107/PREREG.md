# ONE bounded all-candidate advisory + blocked-ingestion pilot

Frozen before launch,2026-11-07. Latest user authorizes exactly this mechanism
implementation and ONE pilot; medium terminal/NO LAUNCH is not reopened. No400/
560,no new worktree/framework/selector,no extra variants. Two arms BOTH O+ +NCU;
M−retains task-local history,only cross-task memory is off. M+memory is advisory
context for ALL3 independently sampled candidates,not a separate/replacement
slot. Existing quality-v5/semantic-applicability-v5 selector and source-context/
parent-relative evidence retained; no new selector/version. Source candidate
protocol off,anchor protocol off. No historical kernels/memory/responses imported.

## Fixed tasks, folds, seeds and budget

10 L1tasks,disjoint from all19 medium tasks,metadata-only selection. “Fresh” means
fresh relative to medium,not historically unseen L1. Families:matmul1/7/9,
conv56/62/57,reduction51/52,activation19/20. No performance-based reselection.

Fixed order BOTH arms/BOTH seeds/null:
F1=[1,56,51,19] → F2=[7,62,52,20] → H=[9,57].
Runseeds241113/241114;independent10-task M−null repeats seed241113 with independent
paired-draw namespace. Five serial trajectories,50 planned outcomes,hard ceiling60.
No optional extra10 outcomes:60 is safety ceiling,not permission to add cells.
Arm order:s241113_m_minus,s241113_m_plus,s241114_m_minus,s241114_m_plus,
s241113_m_minus_null. Real DeepSeek+A30 GPU3;one idle admission,global driver lock.

Candidate_count3/search1,timed-all fastest-correct selection,cpu_workers3,
O+greedy2/top1/bottlenecks1,NCU in both arms,semantic-v3 five checks,IEEE/noTF32,
explicit-state-v1/phase-v2,warmup1000ms/rep100ms. Identical candidate/verification/
optimization ceilings and per-phase timeouts. Existing semantic retrieval calls
are part of M+memory treatment,not extra kernel candidates;report actual token/
HTTP overhead,do not claim equal paid cost. Memory max3 items/16000char context,
no hypothesis/distillation/source-replacement. All3 generation candidates receive
the same retrieved task context;optimizer retains its existing advisory retrieval
from the SAME read-only snapshot plus own task-local diagnoses/NCU history.
Corresponding identical actual requests share attested draws within a seed;
null uses independent draws. Actual timing differences and independent-slot
namespaces preserved. Cache replay is NOT memory efficiency or proof of benefit.

## API credential and latest transport-retry exception

Before preparation verified DEEPSEEK_API_KEY is available by loading
/data/root/work/KernelAgent-memory-v5/.env;anchor has no.env;no key printed.
Launch loads same file (or an already inherited value) and records only presence/
source/match booleans. Missing key=>hold before GPU/inference.

LATEST USER overrides pilot's initial no-API-retry rule: external API/network
errors may automatically retry. Use EXISTING per-attempt-v1 transport,at most2
attempts per logical request,SDK max_retries0,unchanged actual request/phase and
stage deadline. It retries only recognized connection/timeout/408/409/429/5xx;
never completed/truncated/wrong responses,local config/code,correctness or
successful prefixes. No first5xx hold file for this pilot,so existing classified
transient retry can run;all failed attempts remain in transport events with
usage/billing unknown,including failed attempts of ultimately successful calls.
No new trajectory/recovery directory or process restart. Exhausted2-attempt
request=>terminal partial HOLD,not an unbounded repeat. Both arms same policy.

48h whole-batch wall from first launch,12M cumulative observed-token TASK-BOUNDARY
cap,hard60 outcomes;no extension. In-flight overshoot and unknown retry billing
explicit. No second launch or recovery. Local/protocol/infrastructure failure
that does not recover inside that logical request=>hold batch,preserve partial,
report exact command/error,no replacement. Existing monitor3-consecutive ordinary
generation-failure stop retained;ordinary incorrect/OOM retained as outcomes.
Agent sleeps1h then inspects SAME process;budget ledger file-only every60s.
Orchestration stdout/stderr disk-bound BEFORE detachment;BrokenPipeError in
informational output nonfatal. Never kill external GPU processes or poll GPU.

## Blocked memory contract and actual implementation

F1 reads owned empty snapshot S0 for ALL4 tasks. Results are persisted in ordinary
artifacts/runner records,but memory ingestion kwargs queued locally;no readthrough.
Only after F1 final task terminal does runner commit all4,then construct S1.
F2ALL4 tasks read S1;after all4 terminal commit together to S2. H9/57 BOTH read S2;
Hresults NEVER committed or summarized/retrieved into canonical/staging memory.
Failed Foutcomes retained by frozen quality ingestion,not selectively dropped.

Implemented in existing runner.py:_blocked_snapshot/_blocked_ingest and task path:
owned snapshots under own run/memory_snapshots,regular file hashes/version/source
IDs bound in every child memory payload;physical snapshot copies retained after
later commits. Worker MemoryBridge enforces path under own root,namespace/arm,
file hashes,memory version,membership,current-task exclusion. It remains read_only;
no allow_historical_read bypass or owner weakening. Canonical writes only during
fold commit;no children then read it. Commit error is fatal,no later task.
Source task order is explicit (old runner sorted task_ids;blocked schedule now
preserves order). Existing monitor understands pending fold visibility and Hskip.
All-candidate generation uses EXISTING generation_context(anchor=off);per-slot
memory_exposure.json retains context/prompt hashes. Existing ownership limits
remain for source implementations;source candidate off. CPU check verifies fold
barrier,Hnon-ingestion,old snapshot immutability,tamper rejection and all3 contexts;
existing timed/transport/pair checks only,no test tower/no auxiliary GPU trial.

## Opportunity prereg and mechanism evidence

OPPORTUNITY.json binds exact task source/factory/shape/numerical metadata and six
edges:1→7,56→62,51→52,19→20,1→9,7→9. Edges are conditional transfer ideas,
not guaranteed speedups or permission to copy source algebra/shape/precision.
Argmax→argmin must change comparator/identity and preserve index/tie semantics;
ReLU→LeakyReLU must implement negative slope;convolution target KH/KW/channels,
strides,padding/groups and FP32 accumulation retargeted. Task57transpose conv has
NO registered edge from standard56/62. Same-Fsource and Hsource forbidden.
Opportunity O=[7,62,52,20,9],no-opportunity N=[1,56,51,19,57],labels fixed even if
source rejected/failed. Do not relabel based on outcomes. Record eligible→retrieved
→accepted/rejected→implemented→correct→final-performance;valid refusal allowed.
All-slot delivery must be verified from actual memory_exposure/request artifacts,
not inferred from “selected memory candidate” (ALL3 are now conditioned).

## Primary pilot gates:above-null AND opportunity concentration

Final evaluator latency T,not internal optimizer timings. For each target t:
A_t=mean_over2seeds(log(T_Mminus/T_Mplus)),positive=faster with memory.
D_t=log(T_Mminus_null,seed241113/T_Mminus,seed241113).
B_O=mean_O(abs(D_t));B_N=mean_N(abs(D_t));B_all=mean_all10(abs(D_t)).
Report exp(±B) as DESCRIPTIVE null bands,not calibrated significance. One repeat
cannot prove a population confidence bound. Also report each seed and each task,
all-family/fold/Hcoverage,whole-arm GMR descriptively;it is not the sole gate.

GO signal requires ALL:
- all50 tasks complete/correct (10 in each trajectory);no leakage/ownership/
  fidelity/NCU/implementation defect. Retries may succeed,but unresolved API hold
  means coverage unidentified,not pass. Partial/correct-only exclusions cannot pass.
- mean_O(A_t)>B_O strictly,and mean_O advantage positive in EACH of2 seeds.
- opportunity concentration:mean_O(A_t)−mean_N(A_t)>B_all strictly.
- at least3/5 opportunity targets in EACH M+seed have recorded relevant-source
  context actually delivered to ALL3 generation slots;canonical/snapshot source
  membership obeys folds,and no Htask record appears in memory. Missing delivery
  does not justify forcing adoption or adding a selector variant.

Report H9(opportunity)/H57(no-opportunity) separately;two Htargets do not establish
held-out generalization. Different source/target families and5 eligible tasks
are tiny,not powered for5% gains. No retrospective extra target/seed/shuffle test.
Equal-weight intended task denominators retained;ordinary failed candidates count
against coverage;no imputed favorable latency. All baseline/seed/no-memory
branching remains visible. A GO is a bounded signal for review,not proof of
self-evolution and NOT permission to launch400/560. Main400+controls require a
separate reviewed frozen prereg and explicit budget approval. NO GO/null/slower/
partial=>current advisory mechanism has no stable demonstrated benefit in this
setting;stop,no variant ladder. Infrastructure partial is also unidentified,
not proof memory is useless. Current medium stays terminal and cannot be retried.
