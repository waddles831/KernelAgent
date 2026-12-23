import hashlib
from types import SimpleNamespace
import pytest
from kernel_memory.fact_distillation import catalog
from triton_kernel_agent.opt_worker_component.benchmarking.compiler_resources import capture_launches, format_resources


def fake_jit():
    class JIT:
        def __init__(self, name):
            self.__name__ = name
            self.compiled = SimpleNamespace(n_regs=32, n_spills=1246, hash=name,
                metadata=SimpleNamespace(target=SimpleNamespace(backend='cuda'), shared=16384, num_warps=8))
        def run(self, *args, **kwargs):
            return self.compiled
    return JIT


def test_probe_tracks_all_kernels_and_restores_before_timing():
    jit = fake_jit(); original = jit.run
    preprocess, main = jit('pack'), jit('main')
    with capture_launches('source', jit_class=jit, provenance={'cuda_local_words_confirmed': True}) as report:
        preprocess.run(); main.run(); main.run()
    assert jit.run is original
    assert [r['kernel'] for r in report['launches']] == ['pack', 'main']
    assert report['launches'][1]['probe_invocations'] == 2
    assert report['launches'][1]['local_memory_bytes_per_thread'] == 4984
    main.run()  # Later timed invocations must not enter the probe capture.
    assert report['launches'][1]['probe_invocations'] == 2
    assert report['source_sha256'] == hashlib.sha256(b'source').hexdigest()


def test_exception_restores_hook_and_does_not_retry_candidate():
    jit = fake_jit(); original = jit.run
    with pytest.raises(RuntimeError, match='candidate'):
        with capture_launches('x', jit_class=jit, provenance={'cuda_local_words_confirmed': True}) as report:
            jit('main').run()
            raise RuntimeError('candidate failed')
    assert jit.run is original
    assert len(report['launches']) == 1


def test_unknown_units_stay_unknown_and_warmup_is_not_an_observed_launch():
    jit = fake_jit(); kernel = jit('main')
    with capture_launches('x', jit_class=jit, provenance={'cuda_local_words_confirmed': False}) as report:
        kernel.run(warmup=True)
        assert not report['launches']
        kernel.run()
    row, = report['launches']
    assert row['raw_n_spills'] == 1246
    assert row['local_memory_bytes_per_thread'] is None


def test_capture_limit_is_explicit_and_source_mismatch_never_renders_numbers():
    jit = fake_jit()
    with capture_launches('x', jit_class=jit, provenance={'cuda_local_words_confirmed': True}, limit=1) as report:
        jit('pack').run(); jit('main').run()
    assert report['status'] == 'partial' and report['capture_truncated']
    assert 'source hash mismatch' in format_resources(report, 'other')
    assert 'Partial table' in format_resources(report, 'x')


def test_numeric_compiler_facts_require_matching_candidate_source():
    digest = hashlib.sha256(b'x').hexdigest()
    row = {'record_id': 'r1', 'candidate_sha256': digest,
           'code_evidence': {'compiler_resources': {'source_sha256': digest,
              'local_memory_unit': 'bytes_per_thread_static_footprint_not_dynamic_traffic',
              'launches': [{'local_memory_bytes_per_thread': 4984}]}}}
    facts = catalog([row])
    assert any(f['path'].endswith('/local_memory_bytes_per_thread') and f['value'] == 4984 for f in facts)
    row['candidate_sha256'] = 'other'
    with pytest.raises(ValueError, match='source mismatch'):
        catalog([row])


def test_memory_record_and_case_context_keep_source_bound_resources():
    from kernel_memory.quality import enrich_records
    from kernel_memory.experience_v5 import render
    from tests.memory_helpers import make_attempt
    source = 'def kernel_function(x):\n    return x\n'
    jit = fake_jit()
    with capture_launches(source, jit_class=jit, provenance={'cuda_local_words_confirmed': True}) as resources:
        jit('main').run()
    attempt = make_attempt(task_id=1, passed=False, local_speedup=None)
    attempt['provenance'] = {'worker_local_round_num': 1}
    raw = [{'round_num': 1, 'worker_id': 0, 'attempts': [{'round_num': 1,
        'candidate_source': source, 'compiler_resources': resources}]}]
    _, records = enrich_records({'correctness_status': 'project_failed'}, [attempt], {}, raw)
    code = records[0]['code_evidence']
    assert code['compiler_resources']['source_sha256'] == code['sha256']
    item = {'source_id': 's1', 'code_evidence': code, 'experience': {
        'role': 'counterexample', 'task_id': 1, 'conditions': {}, 'transformation': {}}}
    text = render([item], 16000)
    assert 'local bytes/thread=4984' in text
    assert 'Local footprint is not dynamic traffic' in text
    raw[0]['attempts'][0]['compiler_resources'] = dict(resources, source_sha256='wrong')
    with pytest.raises(ValueError, match='source mismatch'):
        enrich_records({'correctness_status': 'project_failed'}, [attempt], {}, raw)
