"""Opt-in common draws for actual NVIDIA optimization worker positions."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path

from .paired_generation_cache import ENV
from .timed_generation import RecordedProvider, save

VERSION = 'worker-phase-request-pair-v1'
FEEDBACK_VERSION = 'shared-code-feedback-v1'
CAPS = {'analysis': 1, 'optimization': 1, 'refinement': 3, 'reflexion': 1}


def payload(config, task_id):
    config.validate()
    if config.optimization_pair_protocol != VERSION or type(task_id) is not int or task_id < 1:
        raise ValueError('Explicit optimization pairing/task required')
    return {'protocol': VERSION, 'pair_id': config.generation_pair_id,
            'pair_cache_dir': str(Path(config.generation_pair_cache_dir).resolve()),
            'task_id': task_id, 'model': config.model}


def schedule(kwargs, round_num, worker_index):
    """Bind actual scheduler positions for memory-on AND memory-off workers."""
    if not kwargs.get('pairing_config'):
        return kwargs
    if type(round_num) is not int or round_num < 1 or type(worker_index) is not int or worker_index < 0:
        raise ValueError('Invalid paired worker scheduler position')
    result = dict(kwargs)
    result['pairing_config'] = dict(kwargs['pairing_config'], global_round=round_num, worker_index=worker_index)
    return result


class State:
    def __init__(self, value, worker_id, workdir):
        self.value = dict(value)
        if (value.get('protocol') != VERSION or value.get('worker_index') != worker_id
                or type(value.get('task_id')) is not int or value['task_id'] < 1
                or type(value.get('global_round')) is not int or value['global_round'] < 1
                or not value.get('pair_id') or not value.get('model')):
            raise ValueError('Unscheduled/mismatched optimization pair worker')
        self.directory = Path(workdir) / 'paired_requests'
        self.directory.mkdir(exist_ok=False)
        self.path = self.directory / 'schedule.json'
        self.data = {'protocol': VERSION, 'position': self.value, 'status': 'initialized',
                     'local_round': None, 'caps': CAPS, 'counts': {}, 'requests': []}
        self.recorders = {}
        self.failure = None
        save(self.path, self.data)

    def healthy(self):
        if self.failure is not None:
            raise RuntimeError('Paired optimizer request failed; no valid fallback outcome') from self.failure

    def begin(self, source, rounds):
        self.healthy()
        if rounds != 1 or self.data['status'] != 'initialized':
            raise ValueError('Paired NVIDIA invocation must run one existing local round exactly once')
        self.data.update(status='running', parent_sha256=hashlib.sha256(source.encode()).hexdigest())
        save(self.path, self.data)

    def local_round(self, round_num):
        self.healthy()
        if round_num != 1 or self.data['status'] != 'running':
            raise ValueError('Unexpected local round in paired NVIDIA worker')
        self.data['local_round'] = round_num
        save(self.path, self.data)

    def fail(self, exc):
        if self.failure is not None:
            return
        self.failure = exc
        self.data.update(status='held', error_type=type(exc).__name__, error=str(exc))
        save(self.path, self.data)

    def finish(self, result):
        self.healthy()
        if self.data['status'] != 'running' or self.data['local_round'] != 1:
            raise ValueError('Paired worker completion requires its scheduled local round')
        self.data.update(status='completed', returned_kernel_sha256=hashlib.sha256(result[1].encode()).hexdigest(),
                         target_success=bool(result[0]))
        save(self.path, self.data)

    def feedback(self, kind, parent, observed, *, candidate=None):
        """Share one real observation at the same search position for exact code."""
        p = self.value
        if not p.get('feedback_protocol'):
            return observed
        parent_sha = hashlib.sha256(parent.encode()).hexdigest()
        if (p['feedback_protocol'] != FEEDBACK_VERSION or not p.get('feedback_start_sha256')
                or self.data['status'] != 'running' or self.data['local_round'] != 1
                or parent_sha != self.data['parent_sha256']):
            raise ValueError('Unbound common-start optimizer feedback')
        binding = {
            'protocol': FEEDBACK_VERSION, 'start_sha256': p['feedback_start_sha256'],
            'task_id': p['task_id'], 'global_round': p['global_round'], 'worker': p['worker_index'],
            'kind': kind, 'parent_sha256': parent_sha,
            'candidate_sha256': hashlib.sha256(candidate.encode()).hexdigest() if candidate is not None else None,
        }
        key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        repository = Path(p['pair_cache_dir']) / p['pair_id'] / 'search_feedback'
        repository.mkdir(parents=True, exist_ok=True)
        path = repository / (key + '.json')
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                save(path, {'binding': binding, 'gpu_id': p['feedback_gpu_id'], 'measurement': observed})
            raw = path.read_bytes()
        result = json.loads(raw)
        if result['binding'] != binding:
            raise ValueError('Shared optimizer feedback binding changed')
        save(self.directory / (kind + '_feedback.json'), {
            'binding': binding, 'observed': observed, 'observed_gpu_id': p['feedback_gpu_id'],
            'shared_path': str(path), 'shared_sha256': hashlib.sha256(raw).hexdigest(),
        })
        return result['measurement']

    @contextmanager
    def scope(self, component):
        p = self.value
        root = Path(p['pair_cache_dir']).resolve() / p['pair_id']
        directory = root / 'optimization' / f"task_{p['task_id']}" / f"global_{p['global_round']}" / f"worker_{p['worker_index']}" / 'local_1' / component
        settings = {ENV: json.dumps({'protocol': VERSION, 'pair_id': p['pair_id'], 'pair_root': str(root),
            'task_id': p['task_id'], 'global_round': p['global_round'], 'worker_index': p['worker_index'],
            'local_round': 1, 'component': component}), 'KERNELAGENT_RESPONSE_CACHE_DIR': str(directory)}
        previous = {key: os.environ.get(key) for key in settings}
        os.environ.update(settings)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:os.environ.pop(key, None)
                else:os.environ[key] = value

    def provider(self, base, component):
        return Provider(self, base, component)


class Provider:
    """Retain provider API helpers while intercepting all paid main-worker calls."""
    def __init__(self, state, base, component):
        self.state, self.base, self.component = state, base, component

    def __getattr__(self, name):
        return getattr(self.base, name)

    def get_multiple_responses(self, *args, **kwargs):
        exc = ValueError('Paired optimizer forbids unpositioned multi-response calls')
        self.state.fail(exc)
        raise exc

    def get_response(self, *args, **kwargs):
        self.state.healthy()
        phase = kwargs.get('phase')
        allowed = {'analysis': {'analysis'}, 'candidate': {'optimization', 'refinement'}, 'reflexion': {'reflexion'}}
        try:
            if (phase not in allowed[self.component] or self.state.data['local_round'] != 1
                    or self.state.data['status'] != 'running'):
                raise ValueError('Unscoped/unsupported optimization provider call')
            key = self.component + '/' + phase
            if key not in self.state.recorders:
                self.state.recorders[key] = RecordedProvider(self.base, self.state.directory / key, max_calls=CAPS[phase])
            recorder = self.state.recorders[key]
            entry = {'component': self.component, 'phase': phase, 'ordinal': recorder.calls, 'status': 'entered'}
            self.state.data['requests'].append(entry)
            save(self.state.path, self.state.data)
            with self.state.scope(self.component):
                reply = recorder.get_response(*args, **kwargs)
            entry['status'] = 'returned'
            self.state.data['counts'][key] = recorder.calls
            save(self.state.path, self.state.data)
            return reply
        except Exception as exc:
            self.state.fail(exc)
            raise


def install(worker, value):
    """Install before the orchestrator can call any model-bearing component."""
    if worker.use_rag:
        raise ValueError('Paired optimization does not support embedding RAG calls')
    state = State(value, worker.worker_id, worker.workdir)
    worker.provider = state.provider(worker.provider, 'reflexion')
    worker.verification_worker.provider = state.provider(worker.verification_worker.provider, 'candidate')
    analyzer = worker.bottleneck_analyzer
    transform = lambda provider: state.provider(provider, 'analysis')
    if hasattr(analyzer, 'set_provider_transform'):
        analyzer.set_provider_transform(transform)
    elif hasattr(analyzer, 'provider'):
        analyzer.provider = transform(analyzer.provider)
    else:
        raise ValueError('Bottleneck component lacks a paired provider injection hook')
    return state
