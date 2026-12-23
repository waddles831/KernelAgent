# FINAL: capped medium diagnostic — no launch

This is the final report for SAME stratified_medium_20261105, seed241108,
original3-slot/four-arm+independent-null protocol. No changed task, completed-cell
rerun, replacement, new recovery or extra experiment. All historical holds and
unknown billing remain. Scientific prereg unchanged; user wall/local-pipe
amendments preserved. Original4-arm PASS is impossible because O− failed; this
is a capped diagnostic, not a full-study release gate.

## Final completion and exact terminal failure

| Arm | Complete/correct of19 | Primary correct of16 | Diagnostic correct of3 |
|---|---:|---:|---:|
| o_minus_m_minus | 19/19 | 16/16 | 3/3 |
| o_minus_m_plus | 19/19 | 16/16 | 3/3 |
| o_plus_m_minus | 19/19 | 16/16 | 3/3 |
| o_plus_m_minus_null | 14/19 | 14/16 | 0/3 |
| o_plus_m_plus | 0/19 | 0/16 | 0/3 |

71/95 outcomes completed, all71 correct. That is NOT95/95 coverage or universal
candidate correctness. Null task63 has an infrastructure-held partial candidate
cell and is NOT counted as a completed task outcome. No O+M+ outcome exists.
Driver3707408,monitor3707526,runner3707527 absent at final check; local04 terminal
at2026-11-06T14:19:49.040577Z. No live process left to wait on or resume.

Null task63 slot2 APIConnectionError “Connection error.”,call
`0c1d056290794f0b829bea3a8bad8713`,151.315s,one HTTP request,unknown usage/billing.
Slots0/1 responses retained; no candidate verification/measurement began for
that task. Existing runner held and exited2 before starting another task; monitor
exit1. Original driver command is bound in local04/detach_launch.json; arm command:

```sh
/data/root/venvs/kernelagent/bin/python3.10 -u scripts/monitor_l1_run.py --config /data/root/work/KernelAgent-memory-v5-anchor/runs/stratified_medium_20261105/configs/o_plus_m_minus_null.json
```

Error evidence:experiments/o_plus_m_minus_null/kernels/063_63_conv_standard_2D__square_input__square_kernel/timed_generation/result.json;
request events and local04/o_plus_m_minus_null.log. No retry under latest explicit
medium-specific cap. Do not apply standing external retry permission to this run.
All runtime/problem/config hashes still match frozen plan, with only the earlier
source-ownership override. No further extension or recovery.

## Whole-arm paired performance (final evaluator)

O−primary16/16 paired GMR M+/M−=**1.033380537**, M+3.34% slower,FAIL≤1.
Family GMR:matmul1.004428,conv1.052270,norm1.147120,reduction0.940560.
Family differences are descriptive small subgroups, not opportunity-stratified
causal estimates. Keep all16 tasks; do not drop norm/conv to claim a win.

O+memory contrast:UNIDENTIFIED, M+unstarted. No O+GMR, noninferiority or beyond-
null memory signal can be computed. This API failure is not evidence O+memory
is harmful or useless; it leaves the key diagnostic incomplete.

## Empty-memory null divergence:partial14/16 only

Same-primary overlap n=14;null/control GMR=1.001292439.
B=mean(abs(log(null/control)))=0.080495325;descriptive band
[exp(−B),exp(B)]=**[0.922659,1.083824]**.
This is NOT the preregistered complete16-task band and has no M+contrast.
Near-unity aggregate null GMR hides opposite per-task swings:task34 ratio0.8372,
task50 0.7582,task55 1.5114. Missing84/85 cannot be assumed exchangeable.
Task63 null failed before evaluation, so its null timing is unknown; do not
reuse historical task63 timing or call it a memory effect. No calibrated
significance claim from one independent null repeat.

## Slot opportunity cost (existing O− candidate measurements only)

All16 primary pairs share identical first-two generated/verified source hashes.
They still have separate measurements, so code identity is not identical timing.
M+slot2 had nonempty memory context on13/16 primary tasks;task2/33/36 had no
delivered context and must not count as active memory successes. All13 active
slot2 candidates passed verification/measurement,9/13 beat their own best
untreated slots0/1 and were selected. However GMR slot2/best01 over these13 is
**1.049274411**:candidate memory slot is4.93% slower geometrically because losses
can outweigh frequent small wins. Task6 memory slot is2.0697×its own best01.
These candidate measurements are not internal optimizer timing or O+final effect.

Control independent slot2 improved own best01 on6/16 tasks;one control slot2
failed target verification and remains in the slot status table. In active
memory tasks34/40/55,control third-slot ratios to best01 are0.7611/0.7596/0.6405;
M+memory ratios0.9999/1.0382/1.2050. Thus a valid memory proposal can lose to
the independent third draw;task34 memory slightly beats its own anchor pair
while surrendering a much better control proposal. This is realized opportunity
cost, not proof memory content is intrinsically harmful. The two untouched
proposals protect M+against selecting a slower memory candidate; they do not
restore the omitted third independent draw. Three-slot budget reduces but does
not remove the policy tradeoff.

Detailed all-slot statuses/timings,source hashes,including failed/empty-context
cases and diagnostic tasks are in FINAL_REVIEW.json. Nonempty context is
delivery, not verified adoption or semantic fidelity. Do not label retrieval
context alone as implemented experience; full mechanism chain not established.
No O+M+slot analysis possible. No new fidelity variants/probes;task83 is not
reopened by an unrelated task63 transport failure.

## Diagnostics and costs

Task63 final latencies:O−M−208.954ms,O−M+137.004ms,O+M−77.099ms;null/M+O+unknown.
Task82:4.70145/3.59350/2.85917ms in same order.
Task83:1.30616/1.30573/1.28548ms. Excluded from medium primary GMR; report only
as diagnostics, not a posthoc subset that reverses primary failure.

Cumulative observed tokens **4,774,196**,338 completed logical API events and
3 errors with unknown usage/billing;one HTTP request for each retained API error.
FINAL_COST_LEDGER.json includes original and all authorized recovery roots with
call-ID dedup;successful copied prefixes not counted again. Provider cache hits
and local shared response replays differ; no memory-efficiency/dollar savings
claim from asymmetric cache reuse. No invented dollar cost for unknown billing.

## One launch/no-launch review

**NO LAUNCH of the400-outcome cumulative study.** O−fails and O+memory effect
is unobserved,so the required clear O+signal beyond complete null band is absent.
Report “stable benefit of the current mechanism not detected;O+unidentified
due to capped infrastructure partial”,not “memory disproven”.No retry,recovery,
new pilot,full study or hidden variant. Current slot-replacement mechanism is
not demonstrated to provide stable policy benefit. Any next mechanism direction
(e.g.all-candidate advisory context) requires explicit prospective review;paper
prereg does not itself authorize a run or justify560 outcomes without signal.

The frozen new paper prereg and its hash manifest are delivered in
docs/ACCUMULATIVE_PREREG_20261106.md and
docs/ACCUMULATIVE_PREREG_FREEZE_20261106.json. Exact80/20,seed/order,116-edge
map,blocked-ingestion implementation points,all-candidate context,400 primary
plus separately proposed160 control/intervention outcomes,power and gates are
fixed on paper. Runtime NOT implemented;prereg NOT yet user-reviewed;no GPU
admission attempted. Analytic power suggests5% is underpowered;accept null.
This final diagnostic does not satisfy longitudinal self-evolution goal,which
remains incomplete. Old2×2 full matrix is retired by user and must not launch.
