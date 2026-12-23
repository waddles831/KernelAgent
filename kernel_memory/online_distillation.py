"""Task-boundary consolidation for a separately opted-in hypothesis treatment."""
import dataclasses
import json
import os
import shutil
import threading
from pathlib import Path
import uuid

from kernel_memory.distillation import VERSION, digest, distill, evidence_packet, reuse_result

_PROVIDER_ENV_LOCK = threading.RLock()


def backend(protocol):
    if protocol == 'mechanism-facts-v1':
        from kernel_memory import fact_distillation
        return fact_distillation
    if protocol == VERSION:
        from kernel_memory import distillation
        return distillation
    raise ValueError('unknown distillation backend')


def validate_sources(store, packet, task_id):
    if packet.get('memory_namespace_id') != store.namespace_id or packet.get('before_task_id') != task_id + 1:
        raise ValueError('distillation namespace/cutoff mismatch')
    source = {r['record_id']: r for r in store.read_task_results() + store.read_attempts()}
    for row in packet['records']:
        raw = source.get(row['record_id'])
        if (row.get('task_id') != task_id or row.get('memory_namespace_id') != store.namespace_id
                or raw is None or digest(raw) != row.get('raw_record_sha256')):
            raise ValueError('distillation no longer matches committed source evidence')


def provider_call(*, model, api_key_env, base_url, events_path, cache_dir=None, phase='memory_distillation', transport_hold_file=None, retry_policy='per-attempt-v1', control_path=None, control_sha256=None):
    if bool(control_path) != bool(control_sha256):
        raise ValueError('Incomplete memory control policy path/hash')
    if retry_policy not in ('per-attempt-v1', 'single-attempt-v1'):
        raise ValueError('Unsupported memory provider retry policy')
    if retry_policy == 'single-attempt-v1':
        from urllib.parse import urlparse
        if urlparse(base_url or '').hostname != 'api.deepseek.com':
            raise ValueError('Single-attempt memory requests require official calibrated endpoint')
    from utils.providers.openai_base import OpenAICompatibleProvider
    from utils.providers.openai_provider import OpenAIProvider

    class DirectProvider(OpenAIProvider):
        def __init__(self, api_key_env, base_url):
            OpenAICompatibleProvider.__init__(self, api_key_env=api_key_env, base_url=base_url)

    def call(prompt):
        # Runner child environments do not configure the parent ingest process.
        # Scope policy/log/cache settings explicitly and restore them afterward.
        settings = {'KERNELAGENT_LLM_POLICY': 'phase-v2',
                    'KERNELAGENT_MEMORY_PROTOCOL': 'quality-v5',
                    'KERNELAGENT_REQUEST_RETRY_POLICY': retry_policy,
                    'KERNELAGENT_LLM_EVENTS': str(events_path),
                    'KERNELAGENT_RESPONSE_CACHE_DIR': str(cache_dir) if cache_dir else None,
                    'KERNELAGENT_RESPONSE_CACHE_EVENTS': str(events_path) + '.cache.jsonl',
                    'KERNELAGENT_PHASE_TIMEOUTS': None}
        if transport_hold_file is not None:
            settings['KERNELAGENT_TRANSPORT_HOLD_FILE'] = str(transport_hold_file)
        from kernelbench_runner.generation_control import PATH_ENV, SHA_ENV
        if control_path:
            if os.environ.get(PATH_ENV) and (
                    Path(os.environ[PATH_ENV]).resolve() != Path(control_path).resolve()
                    or os.environ.get(SHA_ENV) != control_sha256):
                raise ValueError('Memory helper cannot replace ambient control policy')
            settings.update({PATH_ENV: str(control_path), SHA_ENV: control_sha256})
        if control_path or os.environ.get(PATH_ENV):
            from kernelbench_runner.paired_generation_cache import ENV
            settings.update({ENV: None, 'KERNELAGENT_FAIR_COMPARISON': '1'})
        with _PROVIDER_ENV_LOCK:
            previous = {key: os.environ.get(key) for key in settings}
            try:
                for key, value in settings.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                from kernelbench_runner.generation_control import from_environment, OPTIMIZATION_VERSION
                control = from_environment()
                if control and (control.policy['protocol'] != OPTIMIZATION_VERSION or retry_policy != 'single-attempt-v1'):
                    raise ValueError('Bounded paid memory requires optimization control and single-attempt transport')
                provider = DirectProvider(api_key_env=api_key_env, base_url=base_url)
                if control:
                    from kernelbench_runner.timed_generation import RecordedProvider
                    directory = Path(events_path).parent / 'memory_provider_requests' / uuid.uuid4().hex
                    provider = RecordedProvider(provider, directory)
                response = provider.get_response(model, [{'role': 'user', 'content': prompt}],
                                                 phase=phase, max_tokens=16384)
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        metadata = dataclasses.asdict(response)
        metadata.pop('content', None)
        return response.content or '', metadata

    return call


def consolidate_task(store, task_id, call, *, protocol=VERSION):
    """One bounded call per committed source task; deterministic evidence prefix.

    The final task result comes first, then one generation and four optimization
    records if optimization exists, otherwise five generation records. The fact
    backend reserves space for a repeated regression if it falls after the prefix.
    Each source task's hypotheses become available only to later tasks.
    """
    if store.read_only or not store.namespace_id:
        raise ValueError('consolidation requires a writable private run store')
    finals = [r for r in store.read_task_results() if r['task_id'] == task_id]
    if len(finals) != 1:
        raise ValueError('expected exactly one committed final task record')
    attempts = [r for r in store.read_attempts() if r['task_id'] == task_id]
    optimization = [r for r in attempts if r.get('phase') == 'optimization']
    generation = [r for r in attempts if r.get('phase') != 'optimization']
    if protocol == 'mechanism-facts-v1':
        regression = next((r for r in optimization if (r.get('measurement') or {}).get('paired_regression')), None)
        if regression is not None and regression not in optimization[:4]:
            optimization = optimization[:3] + [regression]
    selected = generation[:1] + optimization[:4] if optimization else generation[:5]
    engine = backend(protocol)
    packet = engine.evidence_packet(finals + selected, namespace_id=store.namespace_id,
                             before_task_id=task_id + 1)
    return engine.distill(packet, call, store.directory / 'distillation' / f'task_{task_id:03d}',
                   reuse_existing=True)


def read_prior(store, current_task_id, *, prior_task_ids=None):
    """Revalidate exact input/output before exposing prior hypotheses."""
    directory = store.directory / 'distillation'
    if not directory.exists():
        return []
    committed = {r['task_id'] for r in store.read_task_results()}
    results = []
    for path in sorted(directory.glob('task_*')):
        if path.is_symlink() or any(p.is_symlink() for p in path.rglob('*')):
            raise ValueError('distillation cannot reference an external directory')
        task_id = int(path.name.removeprefix('task_'))
        if (task_id == current_task_id or
                (task_id not in prior_task_ids if prior_task_ids is not None else task_id >= current_task_id)):
            continue
        if task_id not in committed:
            raise ValueError('distillation source task not committed')
        packet = json.loads((path / 'input.json').read_text())
        validate_sources(store, packet, task_id)
        result = backend(packet['version']).reuse_result(packet, path)
        if result['status'] == 'hypotheses_proposed':
            results.append(dict(result, source_task_id=task_id))
    return results


def copy_prefix(source_store, destination_store, allowed_tasks):
    """Copy exact same-lineage call artifacts; never synthesize new hypotheses."""
    if source_store.namespace_id != destination_store.namespace_id or not source_store.namespace_id:
        raise ValueError('distillation recovery must retain namespace')
    allowed = set(allowed_tasks)
    directory = source_store.directory / 'distillation'
    if not directory.exists():
        return
    # Revalidate all retained inputs and responses, including invalid/abstained.
    for path in sorted(directory.glob('task_*')):
        task_id = int(path.name.removeprefix('task_'))
        if task_id not in allowed:
            continue
        if path.is_symlink() or any(p.is_symlink() for p in path.rglob('*')):
            raise ValueError('external distillation artifact')
        packet = json.loads((path / 'input.json').read_text())
        validate_sources(source_store, packet, task_id)
        backend(packet['version']).reuse_result(packet, path)
        target = destination_store.directory / 'distillation' / path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copytree(path, target)


def attach_hypotheses(store, items, current_task_id, *, prior_task_ids=None, control='linked',
                      exact_code_links=True, include_target_boundaries=False,
                      require_matched_target_edits=False):
    """Attach only hypotheses linked to delivered cases, never a hidden bank.

    This is case-linked delivery, not semantic reranking. The target LLM must
    still check all hypothesized prerequisites; exact field citations establish
    neither applicability nor causal validity. When enabled, target outcomes
    are linked only to source proposals implemented in the tested code.
    """
    if control not in ('linked', 'shuffled'):
        raise ValueError('Unknown hypothesis association control')
    prior = read_prior(store, current_task_id, prior_task_ids=prior_task_ids)
    finals = store.read_task_results()
    final_by_id = {r['record_id']: r for r in finals}
    attempts = store.read_attempts()
    committed = {r['task_id'] for r in finals}
    donors = {}
    families = {r['task_id']: tuple(sorted((r.get('task_features') or {}).get('op_hints') or [])) for r in finals}
    if control == 'shuffled' and len(prior) >= 2:
        ordered = sorted(prior, key=lambda r: (families.get(r['source_task_id'], ()), r['source_task_id']))
        # A bijection, chosen from nonzero cyclic shifts using only source
        # family labels. No target outcomes, timing or future tasks determine it.
        shift = max(range(1, len(ordered)), key=lambda offset: sum(
            bool(families.get(r['source_task_id'])) and
            families[r['source_task_id']] != families.get(ordered[(i+offset) % len(ordered)]['source_task_id'])
            for i, r in enumerate(ordered)))
        donors = {r['source_task_id']: ordered[(i+shift) % len(ordered)] for i, r in enumerate(ordered)}
    observations = []
    for raw in attempts:
        task = raw.get('task_id')
        if (task not in committed or task == current_task_id or
                (task not in prior_task_ids if prior_task_ids is not None else task >= current_task_id)):
            continue
        declaration = raw.get('memory_decision') or {}
        exposure = declaration.get('exposure') or {}
        delivered = exposure.get('delivered_source_ids')
        if (exposure.get('task_id') != task or exposure.get('memory_namespace_id') != store.namespace_id
                or not isinstance(delivered, list) or not delivered
                or any(not isinstance(s, str) or not s for s in delivered)):
            continue
        change = raw.get('actual_change') or {}
        source_ids = set(delivered)
        conditions = {}
        parent = (raw.get('code_evidence') or {}).get('parent_sha256')
        measurement = raw.get('measurement')
        scope = ('Observed source delivery; use the declaration and code evidence separately. '
                 'This observation is not proof of adoption or causal memory benefit.')
        if require_matched_target_edits:
            execution = declaration.get('proposal_execution') or {}
            executed = (declaration.get('status') == 'executed_edit' and raw.get('candidate_sha256')
                        and execution.get('candidate_sha256') == raw['candidate_sha256']
                        and execution.get('source_id') in source_ids)
            if ((declaration.get('status') != 'reported' and not executed) or not parent
                    or declaration.get('parent_code_sha256') != parent
                    or change.get('changed') is not True):
                continue
            source_ids.intersection_update(
                comparison.get('source_id') for comparison in declaration.get('implementation') or []
                if comparison.get('status') == 'matches_selected_edit')
            if not source_ids:
                continue
            if (measurement or {}).get('reference_candidate_sha256') != parent:
                measurement = None
            target = (raw.get('experience') or {}).get('conditions') or {}
            conditions = {'target_conditions': {key: target[key] for key in (
                'ops', 'inputs', 'module_parameters', 'state_primary', 'state_metrics', 'tile_values')
                if key in target}}
            scope = ('The tested code matches the target edit proposed for the linked source. '
                     'Its outcome applies to this target parent and timing reference.')
        observations.append((source_ids, {
            'target_task_id': task, 'target_record_id': raw['record_id'],
            'raw_record_sha256': digest(raw), 'retrieval_id': exposure.get('retrieval_id'),
            'self_reported_decision': declaration.get('decision'),
            'declaration_status': declaration.get('status'),
            **({'observed_implementation': declaration['implementation']}
               if declaration.get('implementation') else {}),
            'candidate_sha256': raw.get('candidate_sha256'),
            'parent_sha256': parent,
            'correctness_status': raw.get('correctness_status'),
            'actual_change': {k: change[k] for k in ('status', 'changed', 'observed_facts', 'action_key') if k in change},
            'measurement': measurement,
            'scope': scope, **conditions}))
    for item in items:
        item.pop('hypothesis_control', None)
        item.pop('hypothesis_code_binding', None)
        item.pop('prior_target_boundary', None)
        refs = set(item.get('evidence_ids') or [])
        refs.add(item['source_id'])
        final = final_by_id.get(item['source_id'])
        code_sha = (item.get('code_evidence') or {}).get('sha256')
        if (exact_code_links and item.get('kind') == 'task_result' and final and code_sha
                and item.get('memory_namespace_id') == store.namespace_id
                and final.get('memory_namespace_id') == store.namespace_id
                and item.get('source_task_ids') == [final['task_id']]
                and final['task_id'] != current_task_id
                and (final['task_id'] in prior_task_ids if prior_task_ids is not None else final['task_id'] < current_task_id)
                and final.get('verification_passed') is True
                and final.get('verification_contract') == item.get('verification_contract') == 'semantic-v3'
                and (final.get('code_evidence') or {}).get('sha256') == code_sha):
            matches = [r for r in attempts if r.get('task_id') == final['task_id']
                and r.get('memory_namespace_id') == store.namespace_id
                and r.get('verification_contract') == 'semantic-v3'
                and r.get('verification_passed') is True
                and r.get('phase') == 'optimization'
                and r.get('candidate_sha256') == code_sha
                and (r.get('code_evidence') or {}).get('sha256') == code_sha]
            if matches:
                ids = [r['record_id'] for r in matches]
                refs.update(ids)
                item['hypothesis_code_binding'] = {
                    'case_record_id': final['record_id'], 'source_task_id': final['task_id'],
                    'candidate_sha256': code_sha, 'attempt_record_ids': ids,
                    'scope': 'Exact owned source-task candidate bytes only; not semantic equivalence, causal gain or verified transfer.'}
        linked = [observation for delivered, observation in observations if refs.intersection(delivered)]
        if include_target_boundaries:
            from kernel_memory.source_context import compact_target_observation
            boundary = compact_target_observation(linked)
            if boundary:
                item['prior_target_boundary'] = boundary
        attached = []
        bindings = []
        for result in prior:
            matched = [h for h in result['hypotheses'] if refs.intersection(h['evidence_ids'])]
            donor = donors.get(result['source_task_id']) if control == 'shuffled' else result
            if not matched or donor is None:
                continue
            if control == 'shuffled':
                bindings.append({'case_source_task_id': result['source_task_id'],
                    'hypothesis_source_task_id': donor['source_task_id'],
                    'hypothesis_input_sha256': donor['input_sha256'],
                    'different_known_family': bool(families.get(result['source_task_id'])) and
                        families[result['source_task_id']] != families.get(donor['source_task_id'])})
            for index, hypothesis in enumerate(donor['hypotheses']):
                if control == 'shuffled' or refs.intersection(hypothesis['evidence_ids']):
                    attached.append({
                        'hypothesis_id': donor['input_sha256'][:20] + f'_{index}',
                        'source_task_id': donor['source_task_id'],
                        'verification_status': 'unverified_hypothesis',
                        'reliable_gain_established': False,
                        'content': hypothesis,
                    })
                    if linked:
                        # Whole observations only, bounded independently of outcomes.
                        retained = linked[-3:]
                        while retained and len(json.dumps(retained, ensure_ascii=False, allow_nan=False)) > 6000:
                            retained = retained[1:]
                        attached[-1]['later_target_observations'] = retained
                        attached[-1]['omitted_target_observations'] = len(linked) - len(retained)
        item['distilled_hypotheses'] = attached
        if control == 'shuffled':
            item['hypothesis_control'] = {'mode': control, 'bindings': bindings,
                'status': 'shuffled' if bindings else 'no_eligible_distinct_source',
                'scope': 'Case association intervention only; original hypothesis content, citations and source identity retained.'}
