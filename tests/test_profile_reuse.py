"""Exact profile reuse must skip NCU without sharing failed/stale/mutable evidence."""
import logging
from dataclasses import asdict
from unittest.mock import Mock
import json
import pandas as pd
import pytest
from triton_kernel_agent.opt_worker_component.profiling.kernel_profiler import KernelProfiler, ProfilerResults, ProfilerMetadata


def setup(tmp_path):
    p=KernelProfiler(logging.getLogger('reuse'),tmp_path,tmp_path)
    p.ncu_version='test'
    kernel=tmp_path/'k.py';kernel.write_text('def kernel_function(x): return x')
    problem=tmp_path/'p.py';problem.write_text('shape=16')
    result=ProfilerResults(pd.DataFrame(),{'kernel':{'metric':42}},ProfilerMetadata(str(kernel),str(problem),1,'origin','test'))
    p._profile_kernel_impl=Mock(return_value=result)
    return p,kernel,problem


def test_exact_source_different_artifact_reuses_with_provenance(tmp_path):
    p,k,t=setup(tmp_path)
    original=p.profile_kernel(k,t,1)
    original.metrics['kernel']['metric']=999
    same=tmp_path/'k_sol.py';same.write_bytes(k.read_bytes())
    hit=p.profile_kernel(same,t,2)
    assert p._profile_kernel_impl.call_count==1
    assert hit.metrics['kernel']['metric']==42
    assert hit.metadata.kernel_file==str(same)
    assert hit.metadata.reused_from['kernel_file']==str(k)
    assert hit.metadata.cache_key==original.metadata.cache_key
    saved=json.loads((tmp_path/'round002_ncu_metrics.json').read_text())
    assert saved['metadata']==asdict(hit.metadata)


@pytest.mark.parametrize('change',['kernel','problem','gpu','precision','invocation','template','ncu'])
def test_changed_context_never_reuses(tmp_path,monkeypatch,change):
    p,k,t=setup(tmp_path);p.profile_kernel(k,t,1)
    if change=='kernel':k.write_text(k.read_text()+'\n# changed')
    elif change=='problem':t.write_text('shape=32')
    elif change=='template':
        template=tmp_path/'template';template.write_text(p.wrapper_factory.WRAPPER_TEMPLATE.read_text()+'\n')
        p.wrapper_factory.WRAPPER_TEMPLATE=template
    elif change=='ncu':p.ncu_version='different'
    else:monkeypatch.setenv({'gpu':'CUDA_VISIBLE_DEVICES','precision':'KERNELAGENT_ALLOW_TF32','invocation':'KERNELAGENT_INVOCATION_PROTOCOL'}[change],'changed')
    p.profile_kernel(k,t,2)
    assert p._profile_kernel_impl.call_count==2


def test_failure_and_other_instance_are_not_reused(tmp_path):
    p,k,t=setup(tmp_path);p._profile_kernel_impl.return_value=None
    assert p.profile_kernel(k,t,1) is None
    p.profile_kernel(k,t,2)
    assert p._profile_kernel_impl.call_count==2
    other,_,_=setup(tmp_path);other.profile_kernel(k,t,3)
    assert other._profile_kernel_impl.call_count==1
