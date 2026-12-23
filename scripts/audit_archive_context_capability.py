"""Mechanical audit only: source-use/implementation judgments remain manual."""
import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
import statistics
from types import SimpleNamespace
from scripts.archive_context_capability import BATCH,PREREG,sha,read,write,frozen_review,delivery,measure_command,report
from scripts.recorded_gpu_preflight import verify as verify_preflight


def audit(batch=BATCH):
    from triton_kernel_agent.worker import VerificationWorker
    from kernelbench_runner.project_test import build_kernelagent_test_from_path
    p=frozen_review(batch);phase=read(batch/'phase.json')
    assert phase['phase'] in ('completed_awaiting_manual_review','requires_inspection')
    complete=phase['phase']=='completed_awaiting_manual_review'
    names=[t['name'] for t in p['trials']]
    folders=sorted((batch/'cells').iterdir(),key=lambda f:names.index(f.name)) if (batch/'cells').exists() else []
    assert [f.name for f in folders]==names[:len(folders)] and len(folders)<=4
    assert len(folders)==phase['calls_started'] and (not complete or len(folders)==4)
    bindings={};rows=[];tokens=0;http=0;pids=set();sessions=set()
    def bind(path):
        path=Path(path);bindings[str(path)]=sha(path);return path
    for name in ('plan.json','launch_review.json','launch.json','phase.json'):
        bind(batch/name)
    if (batch/'initial_admission_certificate.json').exists():
        certificate=read(bind(batch/'initial_admission_certificate.json'))
        assert Path(certificate['path'])==batch/'initial_admission.json'
        assert verify_preflight(certificate,gpu_id=p['gpu_id'],max_memory_mib=p['max_memory_mib'])['status']=='idle';bind(certificate['path'])
    else:assert phase['calls_started']==0
    for trial,folder in zip(p['trials'],folders):
        state=next(s for s in p['states'] if s['task_id']==trial['task_id']);src=Path(trial['inputs'])
        messages=read(bind(folder/'messages.json'));assert messages==read(src/(trial['mode']+'_messages.json'))
        started=read(bind(folder/'request_started.json'));assert started['ordinal']==names.index(trial['name'])+1 and started['max_attempts']==1
        assert started['reserved_tokens']==trial['reservation'] and tokens+trial['reservation']<=p['observed_token_stop']
        transport=None
        if (folder/'transport.json').exists():
            transport=read(bind(folder/'transport.json'));assert transport['http_requests_started']==1 and transport['sdk_max_retries']==0;http+=1
        row=dict(name=trial['name'],task_id=trial['task_id'],mode=trial['mode'],status='interrupted',measurement_status='not_run')
        if (folder/'transport_error.json').exists():
            error=read(bind(folder/'transport_error.json'));assert error['usage_unknown'] and not error['retry'];row['billing']='unknown'
        if (folder/'response.json').exists():
            response=read(bind(folder/'response.json'));raw=response['choices'][0]['message']['content'] or ''
            if (folder/'terminal.json').exists():
                term=read(bind(folder/'terminal.json'));assert term['usage']==response['usage']
                assert type(term['usage']['total_tokens']) is int and term['usage']['total_tokens']>=0
                tokens+=term['usage']['total_tokens'];assert tokens==term['observed_tokens']
                assert transport and transport['call_id']==term['call_id']
                assert term['finish_reason']==response['choices'][0]['finish_reason']
                reply=bind(folder/'reply.txt').read_text();assert reply==raw
                row.update(finish_reason=term['finish_reason'],usage=term['usage'])
                code=VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('audit')),reply,prefer_kernel_function=True)
                assert (folder/'candidate.py').exists()==bool(code)
                if code:assert bind(folder/'candidate.py').read_text()==code
                if (folder/'delivery.json').exists():
                    envelope=read(bind(folder/'delivery.json'));assert envelope==delivery(state,trial,folder)
                    assert envelope['archive_only'] and envelope['memory_namespace_id'] is None
                    if trial['mode']=='source':assert (src/'source.py').read_text() in messages[1]['content'] and len(envelope['retrieved'])==1
                    else:assert envelope['retrieved']==[]
                    current=report(reply,envelope,assembled_prompt=messages[1]['content'],parent_source=(src/'parent.py').read_text(),candidate_available=bool(code))
                    assert read(bind(folder/'adoption.json'))==current
                    row['adoption_status']=current['status'];row['delivered_ids']=current['exposure']['delivered_source_ids']
            else:row['billing']='missing_or_invalid_usage'
        if (folder/'measurement_launch.json').exists():
            launch=read(bind(folder/'measurement_launch.json'));assert launch['command']==measure_command(state,trial,folder)
            assert launch['pid'] not in pids;pids.add(launch['pid']);row['measurement_pid']=launch['pid']
            cert=launch['preflight_certificate'];assert Path(cert['path'])==batch/'preflights'/(trial['name']+'.json')
            assert verify_preflight(cert,gpu_id=p['gpu_id'],max_memory_mib=p['max_memory_mib'])['status']=='idle';bind(cert['path'])
            row['measurement_status']='interrupted_child_liveness_requires_original_handle'
            if (folder/'measurement.json').exists():
                m=read(bind(folder/'measurement.json'))
                test=build_kernelagent_test_from_path(src/'problem.py',seed=trial['seed'],evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',num_correct_trials=5)
                for role,check in m['checks'].items():
                    assert role in ('parent','candidate')
                    log=folder/f'measurement_{role}.log';assert Path(check['log'])==log and sha(bind(log))==check['sha256']
                    assert sha(bind(folder/f'measurement_{role}_semantic/kernel.py'))==sha(src/'parent.py' if role=='parent' else folder/'candidate.py')
                    assert bind(folder/f'measurement_{role}_semantic/contract_test.py').read_text()==test
                row.update(semantic_passed=m['semantic_passed'],reference_passed=m['checks']['parent']['passed'],measurement_status='observed')
                if m['semantic_passed']:
                    assert m['parent_sha256']==state['reference_sha256'] and m['candidate_sha256']==sha(folder/'candidate.py') and m['condition_sha256']==state['condition_sha256']
                    assert m['seed']==trial['seed'] and m['evaluation_protocol']=='semantic-v3' and m['precision']=='fp32_ieee_v2' and m['paired_alternating']
                    assert m['session_id'] not in sessions;sessions.add(m['session_id'])
                    for samples in (m['parent_samples_ms'],m['candidate_samples_ms']):assert len(samples)==3 and all(math.isfinite(x) and x>0 for x in samples)
                    ratio=statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms'])
                    resources=read(bind(folder/'resources.json'));assert resources['source_sha256']==sha(folder/'candidate.py')
                    row.update(parent_over_candidate=ratio,retained_parent_gain=max(1,ratio),parent_median_ms=statistics.median(m['parent_samples_ms']),candidate_median_ms=statistics.median(m['candidate_samples_ms']))
                else:
                    assert not all(c['passed'] for c in m['checks'].values());row['retained_parent_gain']=1 if row['reference_passed'] else None
        if (folder/'result.json').exists():
            result=read(bind(folder/'result.json'));row['status']=result['status']
            assert all(result[k]==v for k,v in trial.items()) and result['observed_tokens']==tokens
            assert result['adoption']==read(folder/'adoption.json') and result['usage']==row['usage'] and result['finish_reason']==row['finish_reason']
            if result['status']=='evaluated':assert result['parent_over_candidate']==row['parent_over_candidate']
            if result['status']=='semantic_failed':assert row['semantic_passed'] is False
        elif complete:raise AssertionError('Missing completed trial outcome')
        rows.append(row)
    assert tokens==phase['observed_tokens'] and http<=phase['calls_started']<=4 and tokens<=p['observed_token_stop']
    if complete:
        assert http==4 and phase['completed']==4
        progress=read(bind(batch/'progress.json'));assert progress['completed']==4 and progress['observed_tokens']==tokens
    else:
        hold=read(bind(batch/'hold.json'));assert not hold['automatic_restart']
        if 'preflight_certificate' in hold:
            cert=hold['preflight_certificate'];assert verify_preflight(cert,gpu_id=p['gpu_id'],max_memory_mib=p['max_memory_mib'])['status']!='idle';bind(cert['path'])
    pairs=[]
    for tid in (2,3):
        a=next((r for r in rows if r['task_id']==tid and r['mode']=='none'),None)
        b=next((r for r in rows if r['task_id']==tid and r['mode']=='source'),None)
        valid=all(r and r.get('status') in ('evaluated','semantic_failed') and r.get('retained_parent_gain') is not None for r in (a,b))
        pairs.append(dict(task_id=tid,valid_pair=valid,descriptive_source_over_none_retained_gain=b['retained_parent_gain']/a['retained_parent_gain'] if valid else None))
    value=dict(mechanical_audit_passed=True,complete=complete,archive_only=True,memory_namespace_id=None,
        logical_requests_started=phase['calls_started'],http_requests_recorded=http,observed_tokens=tokens,new_measurement_processes=len(pids),
        rows=rows,pairs=pairs,manual_source_use_review='PENDING',full_release=False,
        scope='Direct archive-context generator ablation; no automatic retrieval, owned M+ memory, parent-relative selector benefit, independent effect or full release.',input_sha256=bindings)
    write(batch/'mechanical_review.json',value)
    print(json.dumps({k:value[k] for k in ('mechanical_audit_passed','complete','logical_requests_started','http_requests_recorded','observed_tokens','pairs')},indent=2))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,default=BATCH);audit(p.parse_args().batch)
