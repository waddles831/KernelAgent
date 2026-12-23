import json
from types import SimpleNamespace
from unittest.mock import Mock

from utils.diagnostic_feedback import bounded_diagnostic
from triton_kernel_agent.worker import VerificationWorker


def test_large_compiler_dump_preserves_root_error_and_bounds_prompt():
    text='Compile failed\n'+('large compiler intermediate representation\n'*100000)+'RuntimeError: shared memory limit exceeded'
    result=bounded_diagnostic(text)
    assert len(result)<=12000 and 'Compile failed' in result
    assert 'shared memory limit exceeded' in result and 'sha256=' in result
    assert bounded_diagnostic('ordinary short error')=='ordinary short error'


def test_refinement_archives_raw_dump_and_sends_only_bounded_feedback(tmp_path):
    worker=VerificationWorker.__new__(VerificationWorker)
    worker.provider=object();worker.logger=Mock();worker.history=[];worker.log_dir=tmp_path
    worker.openai_model='deepseek-flash';worker.no_cusolver=False
    observed={}
    def render(**kwargs):observed.update(kwargs);return json.dumps(kwargs)
    worker.prompt_manager=SimpleNamespace(render_kernel_refinement_prompt=render)
    def call(messages,**kwargs):
        observed['request']=kwargs
        assert len(messages[0]['content'])<26000
        return 'unchanged generated response'
    worker._call_llm=call
    worker._extract_code_from_response=lambda response,**kw:'def kernel_function(x): return x'
    worker._validate_kernel_candidate=lambda code:None
    raw='test failure\n'+('expanded IR\n'*200000)+'OutOfResources: shared memory'
    info={'stdout':raw,'stderr':'','error_type':'compilation'}
    worker._refine_kernel('original kernel',info,'original problem','original test')
    assert observed['kernel_code']=='original kernel' and observed['test_code']=='original test'
    assert observed['request']=={'max_tokens':20000,'phase':'refinement'}
    assert len(observed['error_info']['stdout'])<=12000
    evidence=json.loads(next(tmp_path.glob('refinement_diagnostics_*.json')).read_text())
    assert evidence['raw']['stdout']==raw and info['stdout']==raw
    assert evidence['prompt']['stdout']==observed['error_info']['stdout']


def test_known_invalid_cache_policy_uses_refinement_feedback_without_gpu():
    from triton_kernel_agent.platform_config import get_platform
    from utils.diagnostic_feedback import incompatible_triton_cache_policy
    worker=VerificationWorker.__new__(VerificationWorker)
    worker._platform_config=get_platform('cuda');worker.logger=Mock()
    worker._run_test=Mock(side_effect=AssertionError('must not launch GPU test'))
    source='import triton.language as tl\ndef kernel_function(x):\n return tl.load(x, cache_modifier=".cg", eviction_policy="evict_first")\n'
    passed,stdout,stderr,violation=worker._single_verification_pass(source)
    assert not passed and violation is None  # ordinary refinement, not forbidden-code abort
    assert 'CompilationError' in stderr and 'Omit eviction_policy' in stderr
    worker._run_test.assert_not_called()
    assert incompatible_triton_cache_policy(source.replace(', eviction_policy="evict_first"','')) is None
    assert incompatible_triton_cache_policy(source.replace('import triton.language as tl','import unrelated as tl')) is None
    assert incompatible_triton_cache_policy(source.replace('def kernel_function(x):','def kernel_function(x, tl):')) is None
    assert incompatible_triton_cache_policy(source.replace('eviction_policy="evict_first"','eviction_policy=policy')) is None


def test_diagnostic_summary_preserves_compiler_cause_for_memory():
    from utils.diagnostic_feedback import diagnostic_summary
    from kernel_memory.collector import classify_error
    cause="ptxas /tmp/kernel.ptx, line 75; error   : Modifier '.evict_first' cannot be combined with modifier '.cg'"
    raw='Verification failed after 3 attempts:\n'+('traceback boilerplate\n'*500)+cause+'\n'+('generated IR\n'*500)
    summary=diagnostic_summary(raw)
    assert len(summary)<=400 and "cannot be combined" in summary
    assert classify_error(raw)=='compile_error'
    assert diagnostic_summary('shape mismatch')=='shape mismatch'
