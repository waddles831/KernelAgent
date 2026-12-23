"""Bounded retrieval of *measured* cross-task experience.

Retrieval ranking is intentionally simple, explainable and hardware-scoped:

1. Compatibility: measured performance is only reused when the compatibility
   key matches (same GPU/toolchain).  Foreign-environment items are admitted
   as qualitative hypotheses only when explicitly allowed, and are always
   labeled for mandatory local revalidation.
2. Bottleneck evidence, then task-feature similarity.  ``unknown`` is used when
   profiling was unavailable; nothing is derived from latency alone.
3. Evidence quality (support count / measurement availability), while always
   keeping room for regressions.
4. Cross-task attribution: this long-term-store query excludes the current
   task's records by default. Runtime stores are private to this run. This
   does NOT exclude the current optimization trajectory's short-term history,
   reflexions, verification feedback, profiles or incumbent kernel: those are
   supplied through the normal optimizer context to both M- and M+ arms.
   Opt-in retrieval of saved same-task solutions is a separate same-task-reuse
   treatment, not evidence of cross-task transfer.
"""

from __future__ import annotations

from typing import Any

from kernel_memory.features import compatibility_key, task_similarity
from kernel_memory.store import MemoryStore

_CLAIM_LABEL = "CROSS-TASK EXPERIENCE"

def _known_bottleneck_match(left, right):
    left, right = str(left or "").lower(), str(right or "").lower()
    return left == right and left not in {"", "unknown", "none", "not_applicable", "unprofiled"}



def _record_compat_key(compat: dict[str, Any] | None) -> str | None:
    """Derive the compatibility key from stored fields.

    Deriving rather than trusting a stored ``compatibility_key`` keeps old
    records matchable when the key definition changes.
    """
    if not compat:
        return None
    return compatibility_key(compat)


def _applicability_match(query, source):
    # Environment and a boilerplate class name do not establish transferability.
    generic = {'reshape', 'transpose', 'cat', 'normalization'}
    if query.get('memory_protocol') in ('quality-v2', 'quality-v3', 'quality-v4', 'quality-v5'):
        generic |= {'elementwise', 'loss'}
    if query.get('memory_protocol') in ('quality-v2', 'quality-v3', 'quality-v4', 'quality-v5'):
        qops,sops=set(query.get('op_hints') or []),set(source.get('op_hints') or [])
        if 'conv' in qops and 'conv' in sops and (('depthwise_conv' in qops) != ('depthwise_conv' in sops)):
            return False
    shared = (set(query.get('op_hints') or []) & set(source.get('op_hints') or [])) - generic
    same_source = query.get('source_sha256') and query.get('source_sha256') == source.get('source_sha256')
    return bool(shared or same_source)


def _item_from_summary(
    summary: dict[str, Any],
    *,
    compat_key: str,
    bottleneck: str,
    task_features: dict[str, Any],
    current_task_id: int,
) -> dict[str, Any]:
    evidence_ids = list(summary.get("support_ids") or []) + list(
        summary.get("counterexample_ids") or []
    )
    effect = summary.get("observed_effect") or {}
    observed_bits = []
    if effect.get("mean_local_speedup") is not None:
        observed_bits.append(f"mean local speedup {effect['mean_local_speedup']:.3f}x")
    observed_bits.append(f"support={effect.get('support', 0)}")
    observed_bits.append(f"regressions={effect.get('regressions', 0)}")
    observed_bits.append(f"failures={effect.get('failures', 0)}")
    predicate = summary.get("task_feature_predicate") or {}
    sim = task_similarity(task_features, {
        "source_sha256": None,
        "op_hints": predicate.get("op_hints"),
        "model_class": predicate.get("model_class"),
    })
    source_task_ids = effect.get("source_task_ids") or []
    record_key = _record_compat_key(summary.get("compatibility"))
    return {
        "kind": "summary",
        "source_id": summary.get("summary_id"),
        "version": summary.get("version"),
        "compatibility_match": record_key == compat_key,
        "compatibility_key": record_key,
        "bottleneck_match": _known_bottleneck_match(summary.get("bottleneck_category"), bottleneck),
        "bottleneck_category": summary.get("bottleneck_category"),
        "task_similarity": sim,
        "applicability_match": _applicability_match(task_features, predicate),
        "same_task": int(current_task_id) in [int(t) for t in source_task_ids],
        "source_task_ids": source_task_ids,
        "action": summary.get("action"),
        "transformation_tags": summary.get("transformation_tags") or [],
        "applicability": summary.get("applicability"),
        "observed": "; ".join(observed_bits),
        "caveat": summary.get("caveat"),
        "confidence": summary.get("confidence"),
        "support": effect.get("support", 0),
        "regressions": effect.get("regressions", 0),
        "evidence_ids": evidence_ids,
        "correctness_status": "measured (internal verification gate)",
        "measurement_available": effect.get("mean_local_speedup") is not None,
        "is_failure": int(effect.get("support", 0)) == 0,
    }


def _item_from_attempt(
    attempt: dict[str, Any],
    *,
    compat_key: str,
    bottleneck: str,
    task_features: dict[str, Any],
    current_task_id: int,
) -> dict[str, Any]:
    measurement = attempt.get("measurement") or {}
    local_speedup = measurement.get("local_speedup")
    observed_bits = []
    if measurement.get("available") and local_speedup is not None:
        observed_bits.append(f"local speedup {local_speedup:.3f}x")
    else:
        observed_bits.append("no valid measurement")
    observed_bits.append(
        f"correctness={attempt.get('correctness_status', 'unknown')}"
    )
    failure = attempt.get("failure_category", "none")
    if failure and failure != "none":
        observed_bits.append(f"failure={failure}")
    action = attempt.get("action") or {}
    action_text = action.get("summary") or action.get("recommended_fix") or action.get("config_change")
    record_key = _record_compat_key(attempt.get("compatibility"))
    return {
        "kind": "attempt",
        "source_id": attempt.get("record_id"),
        "version": None,
        "compatibility_match": record_key == compat_key,
        "compatibility_key": record_key,
        "bottleneck_match": _known_bottleneck_match(attempt.get("bottleneck_category"), bottleneck),
        "bottleneck_category": attempt.get("bottleneck_category"),
        "task_similarity": task_similarity(task_features, attempt.get("task_features") or {}),
        "applicability_match": _applicability_match(task_features, attempt.get("task_features") or {}),
        "same_task": int(attempt.get("task_id", -1)) == int(current_task_id),
        "source_task_ids": [attempt.get("task_id")],
        "action": action_text,
        "transformation_tags": attempt.get("transformation_tags") or [],
        "applicability": _attempt_applicability(attempt),
        "observed": "; ".join(observed_bits),
        "caveat": (
            "generation internal correctness test only; no performance or profile evidence"
            if attempt.get("phase") == "generation" else
            "repeated paired slowdown on the source; revalidate on the target"
            if measurement.get("paired_regression") else
            "single attempt; parent-relative optimizer telemetry, not the project evaluator"
        ),
        "confidence": None,
        "support": 1,
        "regressions": 1 if (measurement.get("available") and local_speedup is not None and local_speedup < 1.0) else 0,
        "evidence_ids": [attempt.get("record_id")],
        "correctness_status": attempt.get("correctness_status", "unknown"),
        "measurement_available": bool(measurement.get("available"))
        and local_speedup is not None,
        "is_failure": (
            attempt.get("correctness_status") in ("internal_failed", "project_failed")
            or (local_speedup is not None and local_speedup < 1.0)
            or (not bool(measurement.get("available"))
                and not (attempt.get("phase") == "generation"
                         and attempt.get("correctness_status") in ("internal_passed", "project_passed")))
        ),
    }


def _item_from_task_result(
    record: dict[str, Any],
    *,
    compat_key: str,
    task_features: dict[str, Any],
    current_task_id: int,
) -> dict[str, Any]:
    speedup = record.get("task_speedup_vs_torch_compile")
    source_features = record.get("task_features") or {}
    observed_bits = [f"final status={record.get('evaluation_status')}"]
    if speedup is not None:
        observed_bits.append(f"task speedup vs torch.compile {float(speedup):.3f}x")
    source_measurement = record.get('measurement') or {}
    paired = source_measurement.get('paired_source_timing')
    if paired:
        observed_bits.append(f"paired source speedup vs ordinary incumbent {source_measurement['local_speedup']:.3f}x")
    ops = ", ".join(source_features.get("op_hints") or []) or "unknown ops"
    record_key = _record_compat_key(record.get("compatibility"))
    return {
        "kind": "task_result",
        "source_id": record.get("record_id"),
        "version": None,
        "compatibility_match": record_key == compat_key,
        "compatibility_key": record_key,
        "bottleneck_match": False,
        "bottleneck_category": None,
        "task_similarity": task_similarity(task_features, source_features),
        "applicability_match": _applicability_match(task_features, source_features),
        "same_task": int(record.get("task_id", -1)) == int(current_task_id),
        "source_task_ids": [record.get("task_id")],
        "action": "final verified program for a similar task",
        "transformation_tags": [],
        "applicability": f"ops=[{ops}]; route={record.get('route')}",
        "observed": "; ".join(observed_bits),
        "caveat": (
            "paired source timing applies to the combined change on this workload"
            if paired else "task-level project-evaluator result (vs torch.compile); not a "
            "per-kernel action and not parent-relative"
        ),
        "confidence": None,
        "support": 1,
        "regressions": 1 if (speedup is not None and float(speedup) < 1.0) else 0,
        "evidence_ids": [record.get("record_id")],
        "correctness_status": record.get("correctness_status", "unknown"),
        "measurement_available": speedup is not None,
        "is_failure": (
            record.get("correctness_status") in ("project_failed",)
            or speedup is None
        ),
    }


def _attempt_applicability(attempt: dict[str, Any]) -> str:
    features = attempt.get("task_features") or {}
    ops = ", ".join(features.get("op_hints") or []) or "unknown ops"
    profile = attempt.get("profile") or {}
    status = profile.get("status", "unknown")
    return f"ops=[{ops}]; profile={status}; bottleneck={attempt.get('bottleneck_category') or 'unknown'}"


def _score(item: dict[str, Any], *, compat_key: str) -> float:
    score = 0.0
    if item.get("same_input_geometry"):
        score += 1.0
    if item.get("code_evidence"):
        score += 0.5
    if item.get("compatibility_match"):
        score += 3.0
    if item.get("bottleneck_match"):
        score += 2.0
    score += 1.5 * float(item.get("task_similarity") or 0.0)
    if item.get("kind") == "summary":
        support = int(item.get("support") or 0)
        confidence = float(item.get("confidence") or 0.0)
        score += min(1.0, support / 5.0) + confidence
    if item.get("measurement_available"):
        score += 0.5
    return round(score, 6)


def retrieve_measured(
    store: MemoryStore,
    *,
    compatibility: dict[str, Any],
    task_features: dict[str, Any],
    bottleneck_category: str,
    current_task_id: int,
    max_items: int = 3,
    include_failures: bool = True,
    allow_foreign_compat: bool = False,
    allow_same_task: bool = False,
    phase: str = "generation",
    performance_state: dict | None = None,
    retrieval_policy: str = "normal",
    retrieval_seed: int = 42,
    query_nonce: str = "",
    semantic_pool: bool = False,
    semantic_pool_protocol: str = "score-prefix-v1",
    prefer_distinct_sources: bool = False,
    prior_task_ids: frozenset[int] | None = None,
    require_paired_source_gain: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return ``(items, stats)`` with bounded, ranked measured experience."""
    if retrieval_policy=='disabled':
        return [],{'retrieval_policy':'disabled','retrieval_basis':'disabled','total_candidates':0,'disabled_no_store_read':True}
    if semantic_pool_protocol not in ('score-prefix-v1', 'final-and-change-v1'):
        raise ValueError('Unknown semantic candidate pool protocol')
    if semantic_pool_protocol != 'score-prefix-v1' and (not semantic_pool or retrieval_policy != 'normal'):
        raise ValueError('Source contrasts require normal semantic candidate selection')
    state_excluded=0
    contract_excluded=0
    compat_key = compatibility.get("compatibility_key")
    summaries = store.read_summaries()
    attempts = store.read_attempts()
    task_results = store.read_task_results()

    candidates: list[dict[str, Any]] = []
    for record in task_results:
        candidates.append(
            _item_from_task_result(
                record,
                compat_key=compat_key,
                task_features=task_features,
                current_task_id=current_task_id,
            )
        )
    for summary in summaries:
        candidates.append(
            _item_from_summary(
                summary,
                compat_key=compat_key,
                bottleneck=bottleneck_category,
                task_features=task_features,
                current_task_id=current_task_id,
            )
        )
    for attempt in attempts:
        candidates.append(
            _item_from_attempt(
                attempt,
                compat_key=compat_key,
                bottleneck=bottleneck_category,
                task_features=task_features,
                current_task_id=current_task_id,
            )
        )

    if task_features.get("memory_protocol") in ("quality-v2", "quality-v3", "quality-v4", "quality-v5"):
        records = {r.get("record_id", r.get("summary_id")): r
                   for r in [*task_results, *attempts, *summaries]}
        enriched = []
        for item in candidates:
            record = records[item['source_id']]
            if task_features.get('memory_protocol')=='quality-v5' and record.get('memory_protocol')!='quality-v5':
                contract_excluded+=1
                continue
            required_contract=task_features.get('verification_contract')
            if required_contract=='semantic-v3' and record.get('phase')=='optimization' and record.get('qualification_parent_passed') is False:
                contract_excluded+=1
                continue
            if task_features.get('invocation_protocol')=='explicit-state-v1' and record.get('invocation_protocol')!='explicit-state-v1':
                contract_excluded+=1
                continue
            if required_contract in ('semantic-v2','semantic-v3') and record.get('verification_contract')!=required_contract:
                contract_excluded+=1
                continue
            if required_contract in ('semantic-v2','semantic-v3') and (record.get('kind')=='summary' or record.get('correctness_status') in ('internal_passed','project_passed')) and record.get('verification_passed') is not True:
                contract_excluded+=1
                continue
            if required_contract in ('semantic-v2','semantic-v3') and record.get('phase')=='optimization' and record.get('verification_passed') is True and not record.get('verification_test_sha256'):
                contract_excluded+=1
                continue
            item['verification_contract']=record.get('verification_contract')
            item['memory_namespace_id']=record.get('memory_namespace_id')
            item['verification_passed']=record.get('verification_passed')
            item['error_summary']=record.get('error_summary')
            # Generic generation success is superseded by the project-verified
            # task record. It is archival evidence, not a reusable strategy.
            if record.get('phase') == 'generation':
                continue
            item['memory_protocol'] = task_features['memory_protocol']
            item['runtime'] = (record.get('task_features') or {}).get('runtime')
            item['source_op_hints'] = (record.get('task_features') or {}).get('op_hints')
            item['code_evidence'] = record.get('code_evidence')
            item['effect_evidence'] = record.get('effect_evidence')
            item['action_key'] = record.get('actual_change',{}).get('action_key')
            if task_features.get('memory_protocol') in ("quality-v4", "quality-v5") and record.get('phase')=='optimization':
                # Raw suggestions remain archival. Retrieval can convey only
                # observed implementation facts, failures and uncertain effects.
                if not record.get('actual_change') and not record.get('error_summary'):continue
            if item['kind'] == 'summary':
                examples = [records.get(ref, {}) for ref in record.get('support_ids', [])]
                example = next((r for r in examples if r.get('code_evidence')), examples[0] if examples else {})
                experience = record.get('experience') or {}
                if experience.get('paired_source_timing'):
                    example = next(r for r in examples if r.get('record_id') in experience['evidence_ids'])
                item['code_evidence'] = example.get('code_evidence')
                item['runtime'] = (example.get('task_features') or {}).get('runtime')
                item['effect_evidence']=record.get('effect_evidence')
                item['action_key'] = example.get('actual_change',{}).get('action_key')
                item['example_task_id'] = example.get('task_id')
                item['source_op_hints'] = (example.get('task_features') or {}).get('op_hints')
                # A measured recommendation is a hypothesis about this exact
                # candidate, not proof that the suggested mechanism caused gain.
                item['action'] = (example.get('action') or {}).get('summary') or item['action']
                if not item.get('code_evidence'):
                    continue
            source_runtime = item.get('runtime') or {}
            query_runtime = task_features.get('runtime') or {}
            from kernel_memory.runtime import geometry
            item['same_input_geometry'] = bool(source_runtime.get('inputs')) and geometry(source_runtime.get('effective_evaluation_inputs', source_runtime.get('inputs'))) == geometry(query_runtime.get('inputs'))
            if item['kind'] == 'task_result' and item.get('code_evidence'):
                import json
                item['action'] = 'Verified implementation facts: ' + json.dumps(item['code_evidence'].get('implementation_facts', {}), separators=(',', ':'))
            if task_features.get('memory_protocol')=='quality-v5':
                item['experience']=record.get('experience')
                if not item['experience'] and record.get('kind')=='task_result':
                    # Task-level generation examples are unconfirmed implementations,
                    # with feature applicability only; no measured transformation.
                    from kernel_memory.experience_v5 import conditions
                    item['experience']={'version':'quality-v5','task_id':record.get('task_id'),
                        'role':'implementation_case' if record.get('verification_passed') is True else 'counterexample','conditions':conditions(record.get('task_features',{}),None,''),
                        'transformation':{'kind':'verified_implementation','observed':item.get('action')},
                        'verification_status':'unconfirmed_case','reliable_gain_established':False}
            enriched.append(item)
        candidates = enriched
        if task_features.get("memory_protocol")in ("quality-v3", "quality-v4", "quality-v5") and phase=="optimization" and retrieval_policy=='normal' and not semantic_pool:
            from kernel_memory.state import state_candidates
            previous_count=len(candidates)
            candidates=state_candidates(candidates,records,performance_state)
            state_excluded=previous_count-len(candidates)

    stats: dict[str, Any] = {
        "total_candidates": len(candidates),
        "excluded_state": state_excluded,
        "excluded_verification_contract": contract_excluded,
        "query_state_status": (performance_state or {}).get("status", "missing_query_state") if phase=="optimization" else "not_applicable",
        "excluded_same_task": 0,
        "excluded_future_task": 0,
        "excluded_incompatible": 0,
        "excluded_failures": 0,
        "excluded_irrelevant": 0,
        "foreign_used": False,
    }
    if require_paired_source_gain:
        from kernel_memory.adoption import has_paired_source_gain
        measured = [item for item in candidates if has_paired_source_gain(item)]
        stats['excluded_unpaired_source_edits'] = len(candidates) - len(measured)
        candidates = measured

    filtered: list[dict[str, Any]] = []
    for item in candidates:
        if prior_task_ids is not None and any(
                t not in prior_task_ids or t == current_task_id for t in item.get('source_task_ids', [])):
            stats['excluded_future_task'] += 1
            continue
        if prior_task_ids is None and (store.namespace_id or task_features.get("memory_protocol") in ("quality-v2", "quality-v3", "quality-v4", "quality-v5")) and any(
                int(t) > int(current_task_id) for t in item.get("source_task_ids", []) if t is not None):
            stats["excluded_future_task"] += 1
            continue
        if item.get("same_task") and not allow_same_task:
            stats["excluded_same_task"] += 1
            continue
        if not item.get("compatibility_match"):
            if not allow_foreign_compat:
                stats["excluded_incompatible"] += 1
                continue
            stats["foreign_used"] = True
            item = dict(item)
            item["compatibility_match"] = False
            item["caveat"] = (
                "FOREIGN environment/toolchain; treat as a hypothesis and "
                "revalidate locally. " + (item.get("caveat") or "")
            )
        if not include_failures and item.get("is_failure"):
            stats["excluded_failures"] += 1
            continue
        # A measured, tagged action on the same known bottleneck may transfer
        # across operator families; otherwise require an actual operator match.
        transferable = (item.get('bottleneck_match') and item.get('measurement_available')
                        and bool(item.get('transformation_tags')) and not item.get('is_failure'))
        state_matched = task_features.get('memory_protocol')in ('quality-v3', 'quality-v4', 'quality-v5') and phase=='optimization' and bool(item.get('state_match'))
        if retrieval_policy=='normal' and not semantic_pool and not state_matched and not item.get('applicability_match') and not transferable:
            stats['excluded_irrelevant'] += 1
            continue
        filtered.append(item)

    # Deduplicate near-identical items by (kind, bottleneck, action).
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    if retrieval_policy=='random':
        import random
        import hashlib
        nonce=f'{retrieval_seed}:{current_task_id}:{query_nonce}'
        rng=random.Random(int(hashlib.sha256(nonce.encode()).hexdigest(),16))
        rng.shuffle(filtered)
        order={i['source_id']:j for j,i in enumerate(filtered)}
    for item in sorted(filtered, key=lambda i: (-order[i['source_id']] if retrieval_policy=='random' else ((i["state_match"]["score"],_score(i,compat_key=compat_key)) if i.get("state_match") else (_score(i,compat_key=compat_key),0))), reverse=True):
        if item.get("kind") == "task_result":
            key = ("task_result", str(item.get("source_id")), "")
        else:
            key = (
                str(item.get("kind")),
                str(item.get("bottleneck_category")),
                str(item.get("action_key") or item.get("action")) if item.get("memory_protocol") in ("quality-v4", "quality-v5") else str(item.get("action"))[:120],
            )
        if item.get("state_match"):
            key=(*key,item.get("outcome"),(item.get("before_state") or {}).get("state_id"))
        if key in seen:
            continue
        seen.add(key)
        item["score"] = item["state_match"]["score"] if item.get("state_match") else _score(item, compat_key=compat_key)
        deduped.append(item)

    if task_features.get("memory_protocol") in ("quality-v4", "quality-v5"):
        from kernel_memory.semantics import deduplicate
        deduped=deduplicate(deduped)
    if task_features.get('memory_protocol')=='quality-v5':
        from kernel_memory.experience_v5 import applicability, diversify
        target=dict(task_features.get('experience_conditions') or {})
        target['phase']=phase
        qualified=[]
        verifications={}
        registry=store.directory/'experience_verifications.jsonl'
        if registry.exists():
            import json
            verifications={row['experience_id']:row for row in store.read_verifications()}
        for item in deduped:
            if item.get('experience'):
                entry=verifications.get(item['experience'].get('experience_id'))
                if entry:
                    from kernel_memory.experience_v5 import promotion
                    validation=promotion(item['experience'],entry.get('repeat_evidence',[]),entry.get('semantic_qualification'))
                    item['experience']=dict(item['experience'],verification_status=validation['status'],reliable_gain_established=validation['reliable_gain_established'],repeat_validation=validation)

            if not item.get('experience'):continue
            match=applicability(item['experience'],target)
            item['applicability']=match
            hard_mismatch = set(match['reasons']).intersection({'precision_mismatch', 'invocation_mismatch'})
            if match['eligible'] or retrieval_policy=='random' or (semantic_pool and not hard_mismatch):qualified.append(item)
        if retrieval_policy=='normal':
            qualified.sort(key=lambda i:(bool(i['applicability'].get('transfer_verified')),bool(i['experience'].get('reliable_gain_established')),i.get('score',0)),reverse=True)
        selected=diversify(qualified,max_items)
        if semantic_pool:
            # Broad deterministic candidate generation; semantics decide delivery.
            # Limit per-task dominance without suppressing all negative evidence.
            selected=[]
            counts={}
            for item in qualified:
                task=(item.get('experience') or {}).get('task_id')
                if counts.get(task, 0)>=2:continue
                selected.append(item);counts[task]=counts.get(task,0)+1
                if len(selected)>=max_items:break
            if semantic_pool_protocol == 'final-and-change-v1':
                from kernel_memory.candidate_pool import source_contrasts
                selected = source_contrasts(qualified, max_items, prefer_distinct_sources=prefer_distinct_sources)
                stats['semantic_pool_protocol'] = semantic_pool_protocol
                stats['pool_selected_source_ids'] = [i['source_id'] for i in selected]
                stats['pool_omitted_source_ids'] = [i['source_id'] for i in qualified
                    if i['source_id'] not in stats['pool_selected_source_ids']]
        stats['applicability_excluded']=len(deduped)-len(qualified)
        stats['diversity_excluded']=len(qualified)-len(selected)
    else:
        selected=deduped[:max_items]
    if task_features.get("memory_protocol")in ("quality-v3", "quality-v4") and phase=="optimization" and include_failures and max_items>=2:
        negative=next((i for i in deduped if i.get("outcome") in ("failed","regressed")),None)
        if negative and negative not in selected:
            selected=selected[:max_items-1]+[negative]
    stats["retrieval_basis"] = "profile_state" if task_features.get("memory_protocol")in ("quality-v3", "quality-v4", "quality-v5") and phase=="optimization" else "task_features"
    stats['retrieval_policy']=retrieval_policy
    if semantic_pool:stats['retrieval_basis']='semantic_candidate_pool'
    if retrieval_policy=='disabled':selected=[]
    return selected, stats


def build_experience_context(
    items: list[dict[str, Any]],
    *,
    memory_version: str | None,
    frozen: bool,
    compatibility: dict[str, Any],
    budget_chars: int = 4000,
) -> str:
    """Render measured experience as a clearly-labeled prompt block."""
    if not items:
        return ""
    if any(item.get("memory_protocol") in ("quality-v2", "quality-v3", "quality-v4", "quality-v5") for item in items):
        from kernel_memory.quality import render_context
        return render_context(items, memory_version, frozen, compatibility, budget_chars)

    gpu = compatibility.get("gpu_name") or "unknown GPU"
    header = (
        f"{_CLAIM_LABEL} (memory_version={memory_version or 'unknown'}, "
        f"frozen={'yes' if frozen else 'no'}, environment={gpu}):\n"
        "These are prior task results and attempt records. Generation-only records establish internal correctness, not performance; only explicitly measured entries provide timing evidence. "
        "They are conditional and are NOT guaranteed to transfer; revalidate "
        "the idea against this kernel's own measurements before trusting it. "
        "Failed and regression evidence is included deliberately.\n"
    )
    lines = [header]
    for index, item in enumerate(items, start=1):
        evidence = ", ".join(str(e) for e in (item.get("evidence_ids") or [])[:6])
        lines.append(
            f"[M{index}] kind={item.get('kind')} bottleneck={item.get('bottleneck_category')} "
            f"action={item.get('action')}\n"
            f"    observed: {item.get('observed')}\n"
            f"    applicability: {item.get('applicability')}\n"
            f"    caveat: {item.get('caveat')}\n"
            f"    evidence_ids: [{evidence}]"
        )
    lines.append(
        "\nNOTE: static RAG code examples (if any) are provided separately and "
        "are general patterns, not measured experience."
    )
    text = "\n".join(lines)
    if budget_chars and len(text) > budget_chars:
        text = text[:budget_chars] + "\n... (experience block truncated)"
    return text
