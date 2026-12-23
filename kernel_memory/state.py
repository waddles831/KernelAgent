"""Versioned, profile-grounded states for cross-task optimization retrieval.

A matching primary label alone is insufficient. Raw NCU values and exact source
identity remain attached; missing or ambiguous profiles never become zeroes.
Thresholds are explicit matching heuristics, not learned hardware laws.
"""
import hashlib
import math
from kernel_memory.schema import stable_hash

VERSION='bottleneck-state-v1'
METRICS={
 'memory_pct':('gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed',),
 'compute_pct':('sm__throughput.avg.pct_of_peak_sustained_elapsed',),
 'dram_pct':('dram__throughput.avg.pct_of_peak_sustained_elapsed','gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'),
 'occupancy_pct':('sm__warps_active.avg.pct_of_peak_sustained_active',),
 'load_efficiency_pct':('smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct',),
 'long_scoreboard_pct':('smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct',),
 'short_scoreboard_pct':('smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct',),
 'barrier_pct':('smsp__warp_issue_stalled_barrier_per_warp_active.pct',),
 'l1_hit_pct':('l1tex__t_sector_hit_rate.pct',),
 'l2_hit_pct':('lts__t_sector_hit_rate.pct',),
 'tensor_pct':('sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed','sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active'),
 'registers_per_thread':('launch__registers_per_thread',),
}


def number(value):
    try: value=float(str(value).replace(',',''))
    except (ValueError,TypeError):return None
    return value if math.isfinite(value) and value>=0 else None


def build_state(primary, diagnoses, ncu_metrics, source, *, primary_source='diagnosis', normalize=False):
    raw=ncu_metrics or {}
    attribution=raw.get('__profile_attribution__')
    if attribution is not None:
        from kernel_memory.profile_attribution import selected_metrics
        selected=selected_metrics(raw)
        name=attribution.get('selected_kernel')
        raw={name:selected} if name and selected else {}
    # Never attribute the first kernel's profile to a whole multi-kernel program.
    kernels={k:v for k,v in raw.items() if isinstance(v,dict)
             and not k.startswith(('at::','void at::'))}
    status='observed' if len(kernels)==1 else 'missing_profile' if not kernels else 'multi_kernel_unattributed'
    flat=next(iter(kernels.values()),{}) if len(kernels)==1 else {}
    values={};provenance={}
    for name,keys in METRICS.items():
        if name=="memory_pct" and not normalize:continue
        for key in keys:
            value=number(flat.get(key))
            if value is not None:
                values[name]=value;provenance[name]=key;break
    if status=='observed' and len(values)<2:status='insufficient_metrics'
    if primary not in ('memory','compute','underutilized'):status='unknown_primary'
    diagnosed_primary=primary
    raw_values=dict(values)
    if normalize and status in ("observed","unknown_primary") and len(values)>=2:
        memory_key="memory_pct" if "memory_pct" in values else "dram_pct"
        if "compute_pct" in values and memory_key in values:
            compute,memory=values["compute_pct"],values[memory_key]
            primary="underutilized" if max(compute,memory)<60 else "memory" if memory>=compute else "compute"
            status="observed"
        else:
            primary="unknown";status="insufficient_primary_metrics"
        primary_source="normalized_roofline"
        # A reported zero without a valid traffic denominator is not evidence
        # of inefficient accesses. Preserve it separately for investigation.
        if values.get("load_efficiency_pct")==0:values.pop("load_efficiency_pct")
    version="bottleneck-state-v3" if attribution is not None else "bottleneck-state-v2" if normalize else VERSION
    secondary=[]
    for name,threshold,below,tag in (
        ('occupancy_pct',25,True,'low_occupancy'),('load_efficiency_pct',60,True,'inefficient_loads'),
        ('long_scoreboard_pct',30,False,'memory_dependency_stalls'),
        ('short_scoreboard_pct',20,False,'short_scoreboard_stalls'),
        ('barrier_pct',15,False,'barrier_stalls'),('l1_hit_pct',40,True,'low_l1_hit_rate'),
        ('l2_hit_pct',40,True,'low_l2_hit_rate'),('registers_per_thread',128,False,'high_register_count'),
        ('dram_pct',60,False,'high_dram_throughput'),('compute_pct',60,False,'high_compute_throughput')):
        if name in values and (values[name]<threshold if below else values[name]>=threshold):secondary.append(tag)
    # Keep all diagnosis descriptions as interpretation, not numeric evidence.
    interpretations=[d.to_dict() if hasattr(d,'to_dict') else d for d in diagnoses]
    buckets={k:int(v//(32 if k=='registers_per_thread' else 20)) for k,v in values.items()}
    return {'version':version,'diagnosed_primary':diagnosed_primary,'primary_conflict':primary!=diagnosed_primary,'classification_memory_basis':('aggregate_memory_pct' if 'memory_pct' in values else 'dram_pct_only' if 'dram_pct' in values else 'unavailable') if normalize else 'diagnosis','raw_metric_observations':raw_values,'status':status,'primary':primary,'primary_source':primary_source,
            'secondary':sorted(secondary),'metrics':values,'metric_provenance':provenance,
            'diagnoses':interpretations,'kernel_names':sorted(kernels),'profile_attribution':attribution, 'profile_scope':('dominant_component_of_captured_invocation' if attribution and len(kernels)==1 else 'single_triton_kernel' if len(kernels)==1 else 'unattributed'),
            'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'state_id':stable_hash(version,primary,sorted(secondary),buckets)[:16]}


def similarity(query,source):
    """Return an auditable score or None; no operator-only fallback."""
    if not query or not source or any(s.get('status')!='observed' for s in (query,source)) or query.get('version')!=source.get('version') or query.get('version') not in (VERSION,'bottleneck-state-v2','bottleneck-state-v3'):return None
    if query['primary']!=source['primary']:return None
    qm,sm=query['metrics'],source['metrics'];common=sorted(set(qm)&set(sm))
    if len(common)<2:return None
    distance=sum(min(1,abs(qm[k]-sm[k])/(256 if k=='registers_per_thread' else 100)) for k in common)/len(common)
    numeric=1-distance
    qa,sa=set(query['secondary']),set(source['secondary'])
    secondary=len(qa&sa)/len(qa|sa) if qa|sa else None
    if qa and sa and not qa&sa:return None
    score=numeric if secondary is None else .65*numeric+.35*secondary
    if numeric<.70 or score<.72:return None
    return {'score':round(score,6),'metric_similarity':round(numeric,6),'secondary_similarity':secondary,
            'shared_metrics':common,'shared_secondary':sorted(qa&sa),'primary_match':True}


def outcome(attempt):
    if attempt.get('correctness_status') not in ('internal_passed','project_passed'):return 'failed'
    delta=(attempt.get('measurement') or {}).get('local_speedup')
    return 'unmeasured' if delta is None else 'regressed' if delta<1 else 'improved' if delta>1 else 'unchanged'


def summary_outcome(record):
    effect=record.get('observed_effect') or {}
    if effect.get('failures',0):return 'failed'
    if effect.get('regressions',0):return 'regressed'
    if effect.get('improvements',0):return 'improved'
    return 'unchanged'


def state_candidates(items, records, query):
    selected=[]
    for item in items:
        r=records[item['source_id']]
        # Final task speedup and generation success cannot stand in for a
        # bottleneck-conditioned optimization attempt.
        if item['kind']=='task_result' or r.get('phase')=='generation':continue
        before=r.get('before_state');match=similarity(query,before)
        if match is None:continue
        item.update(state_match=match,before_state=before,after_state=r.get('after_state'),
                    outcome=(outcome(r) if item['kind']=='attempt' else summary_outcome(r)) if r.get('memory_protocol') in ("quality-v4", "quality-v5") else (outcome(r) if item['kind']=='attempt' else 'strategy_summary'),
                    error_summary=r.get('error_summary'),memory_protocol=r.get('memory_protocol','quality-v3'))
        selected.append(item)
    return selected
