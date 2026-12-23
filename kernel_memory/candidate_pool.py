"""Optional bounded source contrasts before LLM applicability selection."""
DEFAULT = 'score-prefix-v1'
VERSION = 'final-and-change-v1'


def source_contrasts(items, max_items):
    """Keep qualified final code plus a boundary/distinct change per source.

    Inputs already passed namespace, task-cutoff, contract and hard-mismatch
    filters and are ranked. No performance ratios with different references are
    compared. Final selection is evidence of a source implementation, not proof
    of target utility. No records are mutated or promoted.
    """
    if max_items < 1:
        return []
    groups = {}
    for item in items:
        task = (item.get('experience') or {}).get('task_id')
        groups.setdefault(task, []).append(item)
    selected = []
    for group in groups.values():
        final = next((i for i in group if i.get('kind') == 'task_result'
                      and i.get('verification_passed') is True
                      and (i.get('code_evidence') or {}).get('sha256')), None)
        if final is None:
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
    return [dict(i, candidate_pool_role=(
        'final_selected_source_implementation' if i.get('kind') == 'task_result'
        and i.get('verification_passed') is True else
        'source_counterexample' if (i.get('experience') or {}).get('role') == 'counterexample'
        else 'source_transformation_or_case')) for i in selected]
