"""Task-boundary consolidation for a separately opted-in hypothesis treatment."""
import dataclasses
import json
import os
import shutil
import threading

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


def provider_call(*, model, api_key_env, base_url, events_path, cache_dir=None, phase='memory_distillation'):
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
                    'KERNELAGENT_REQUEST_RETRY_POLICY': 'per-attempt-v1',
                    'KERNELAGENT_LLM_EVENTS': str(events_path),
                    'KERNELAGENT_RESPONSE_CACHE_DIR': str(cache_dir) if cache_dir else None,
                    'KERNELAGENT_RESPONSE_CACHE_EVENTS': str(events_path) + '.cache.jsonl',
                    'KERNELAGENT_PHASE_TIMEOUTS': None}
        with _PROVIDER_ENV_LOCK:
            previous = {key: os.environ.get(key) for key in settings}
            try:
                for key, value in settings.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                provider = DirectProvider(api_key_env=api_key_env, base_url=base_url)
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
    records if optimization exists, otherwise five generation records, in stored
    order regardless of success or speed. Each source task's hypotheses
    become available only to later tasks. No external bank is read.
    """
    if store.read_only or not store.namespace_id:
        raise ValueError('consolidation requires a writable private run store')
    finals = [r for r in store.read_task_results() if r['task_id'] == task_id]
    if len(finals) != 1:
        raise ValueError('expected exactly one committed final task record')
    attempts = [r for r in store.read_attempts() if r['task_id'] == task_id]
    optimization = [r for r in attempts if r.get('phase') == 'optimization']
    generation = [r for r in attempts if r.get('phase') != 'optimization']
    selected = generation[:1] + optimization[:4] if optimization else generation[:5]
    engine = backend(protocol)
    packet = engine.evidence_packet(finals + selected, namespace_id=store.namespace_id,
                             before_task_id=task_id + 1)
    return engine.distill(packet, call, store.directory / 'distillation' / f'task_{task_id:03d}',
                   reuse_existing=True)


def read_prior(store, current_task_id):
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
        if task_id >= current_task_id:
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


def attach_hypotheses(store, items, current_task_id):
    """Attach only hypotheses linked to delivered cases, never a hidden bank.

    This is case-linked delivery, not semantic reranking. The target LLM must
    still check all hypothesized prerequisites; exact field citations establish
    neither applicability nor causal validity.
    """
    prior = read_prior(store, current_task_id)
    for item in items:
        refs = set(item.get('evidence_ids') or [])
        refs.add(item['source_id'])
        attached = []
        for result in prior:
            for index, hypothesis in enumerate(result['hypotheses']):
                if refs.intersection(hypothesis['evidence_ids']):
                    attached.append({
                        'hypothesis_id': result['input_sha256'][:20] + f'_{index}',
                        'source_task_id': result['source_task_id'],
                        'verification_status': 'unverified_hypothesis',
                        'reliable_gain_established': False,
                        'content': hypothesis,
                    })
        item['distilled_hypotheses'] = attached
