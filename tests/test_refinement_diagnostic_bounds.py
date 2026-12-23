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
