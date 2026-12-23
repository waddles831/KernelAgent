import copy
import hashlib
import pytest
from kernel_memory.code_structure import loop_structure, format_loops
from kernel_memory.quality import code_evidence
from kernel_memory.fact_distillation import catalog
from kernelbench_runner.config import RunnerConfig
from utils.protocol_contract import prefix_identity

SOURCE = '''import triton
import triton.language as language
@triton.jit
def main(X, KH: language.constexpr):
    for ci in range(64):
        for kh in language.static_range(KH):
            X = X + kh
def kernel_function(x):
    return x
def reference_test():
    for ignored in range(1000):
        pass
'''


def test_loops_keep_nesting_alias_syntax_and_exclude_reference_harness():
    observed = loop_structure(SOURCE)
    assert [(r['function'],r['nesting_depth'],r['iterator_call_syntax']) for r in observed['loops']] == [
        ('main',0,'range'),('main',1,'language.static_range')]
    assert 'not proof' in observed['scope']
    assert observed['source_sha256'] == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert 'language.static_range(KH)' in format_loops(observed,observed['source_sha256'])
    assert 'mismatch' in format_loops(observed,'wrong')


def test_missing_invalid_and_truncated_are_explicit():
    assert loop_structure(None)['status'] == 'no_candidate_source'
    assert loop_structure('for (')['status'] == 'unparseable'
    observed = loop_structure(SOURCE,limit=1)
    assert observed['truncated'] and len(observed['loops']) == 1


def test_new_loop_facts_work_for_task_records_and_attempts_and_bind_hash():
    code = code_evidence(SOURCE)
    row = {'record_id':'task1','code_evidence':code}
    facts = catalog([row])
    assert any(f['path'].endswith('/iterator_expression') and f['value']=='language.static_range(KH)' for f in facts)
    bad = copy.deepcopy(row); bad['candidate_sha256']='wrong'
    with pytest.raises(ValueError,match='source mismatch'): catalog([bad])


def test_new_observation_identity_prevents_old_memory_prefix_reuse():
    c = RunnerConfig(memory_protocol='quality-v5',memory_mode='continual')
    assert prefix_identity(c)['memory_code_structure_protocol'] == 'loop-structure-v1'
    c.memory_mode='off'
    assert 'memory_code_structure_protocol' not in prefix_identity(c)


def test_complete_prompt_budget_prunes_whole_trailing_records_not_facts():
    from kernel_memory.fact_distillation import evidence_packet, build_prompt
    records = [{'record_id':f'r{i}','task_id':1,'memory_namespace_id':'own',
                'code_evidence':{**code_evidence(SOURCE),'excerpt':'x'*4000},
                'correctness_status':'internal_failed'} for i in range(3)]
    packet = evidence_packet(records,namespace_id='own',before_task_id=2,max_prompt_chars=10000)
    assert len(build_prompt(packet)) <= 10000
    kept = [r['record_id'] for r in packet['records']]
    assert kept + packet['omitted_record_ids'] == ['r0','r1','r2']
    assert packet['fact_catalog'] == catalog(packet['records'])


def test_budget_drops_generation_detail_before_optimization_contrasts():
    from kernel_memory.fact_distillation import evidence_packet
    records = [{'record_id':f'r{i}','task_id':1,'memory_namespace_id':'own',
                'phase':phase, 'code_evidence':{**code_evidence(SOURCE),'excerpt':'x'*4000}}
               for i,phase in enumerate(('task','generation','optimization'))]
    packet = evidence_packet(records,namespace_id='own',before_task_id=2,max_prompt_chars=18000)
    assert [r['record_id'] for r in packet['records']] == ['r0','r2']
    assert packet['omitted_record_ids'] == ['r1']
