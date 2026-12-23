"""Optional bounded source contrasts before LLM applicability selection."""
DEFAULT = 'score-prefix-v1'
VERSION = 'final-and-change-v1'


def source_contrasts(items, max_items, *, prefer_distinct_sources=False):
    """Keep qualified final code plus a boundary/distinct change per source.

    Inputs already passed namespace, task-cutoff, contract and hard-mismatch
    filters and are ranked. No performance ratios with different references are
    compared. Final selection is evidence of a source implementation, not proof
    of target utility. No records are mutated or promoted.
    """
    if max_items < 1:
        return []
    if prefer_distinct_sources:
        paired = next((item for item in items if item.get('compatibility_match')
                       and item.get('applicability_match') and _measured_change(item)
                       and item['experience'].get('paired_source_timing')), None)
        if paired is not None:
            items = [paired] + [item for item in items if item is not paired]
    groups = {}
    for item in items:
        task = (item.get('experience') or {}).get('task_id')
        groups.setdefault(task, []).append(item)
    selected = []
    alternatives = []
    for group in groups.values():
        final = next((i for i in group if i.get('kind') == 'task_result'
                      and i.get('verification_passed') is True
                      and (i.get('code_evidence') or {}).get('sha256')), None)
        if prefer_distinct_sources:
            measured = [item for item in group if _measured_change(item)]
            positive = next((item for item in measured if item['experience'].get('paired_source_timing')),
                            measured[0] if measured else None)
            representative = positive or final or group[0]
            selected.append(representative)
            boundary = next((item for item in group if item is not representative
                             and item['experience'].get('role') == 'counterexample'), None)
            if boundary is not None:
                alternatives.append(boundary)
        elif final is None:
            selected.extend(group[:min(2, max_items-len(selected))])
        else:
            selected.append(final)
            others = [i for i in group if i is not final and i.get('kind') != 'task_result']
            # A contradictory/negative observation remains useful even when
            # its code hash equals the final code; do not hide that boundary.
            boundary = next((i for i in others if (i.get('experience') or {}).get('role') == 'counterexample'), None)
            distinct = next((i for i in others if (i.get('code_evidence') or {}).get('sha256')
                             != final['code_evidence']['sha256']), None)
            alternative = boundary if boundary is not None else distinct
            if alternative is not None and len(selected) < max_items:
                selected.append(alternative)
        if len(selected) >= max_items:
            break
    if prefer_distinct_sources and alternatives and max_items > 1:
        # Keep at least one empirical boundary without spending half the packet
        # on a second example from the same prior tasks.
        retained = selected[:max_items - 1]
        kept_tasks = {item['experience']['task_id'] for item in retained}
        boundary = next((item for item in alternatives if item['experience']['task_id'] in kept_tasks), None)
        if boundary is not None:
            selected = retained + [boundary]
    return [dict(i, candidate_pool_role=(
        'final_selected_source_implementation' if i.get('kind') == 'task_result'
        and i.get('verification_passed') is True else
        'source_counterexample' if (i.get('experience') or {}).get('role') == 'counterexample'
        else 'source_transformation_or_case')) for i in selected]


def _measured_change(item):
    experience = item.get('experience') or {}
    observed = (experience.get('transformation') or {}).get('observed') or {}
    speedup = experience.get('observed_speedup')
    return (isinstance(observed, dict) and observed.get('changed') is True
            and item.get('verification_passed') is True
            and type(speedup) in (int, float) and speedup > 1.0
            and experience.get('parent_sha256') is not None
            and experience['parent_sha256'] == experience.get('timing_reference_sha256'))
