import json
from pathlib import Path
import pandas as pd
import pytest
from kernel_memory.profile_attribution import attribute,selected_metrics,RESERVED,DURATION,load_launches
from kernel_memory.experience_v5 import conditions,make_experience,applicability,diversify,parse_decision,promotion,digest,render


def test_configuration_label_requires_unchanged_computation_structure():
 from kernel_memory.experience_v5 import transformation_kind
 parent='def kernel_function(x):\n    BLOCK = 32\n    return x + BLOCK\n'
 assert transformation_kind(parent,parent.replace('32','64'))=='tile_configuration'
 # Same primitives and a changed tile value must not hide a different operation.
 assert transformation_kind(parent,parent.replace('32','64').replace('x + BLOCK','x * BLOCK'))=='source_rewrite'
 assert transformation_kind(parent,None)=='source_rewrite'
 import hashlib
 candidate=parent.replace('32','64').replace('x + BLOCK','x * BLOCK')
 record={'record_id':'mixed','candidate_sha256':hashlib.sha256(candidate.encode()).hexdigest(),
         'actual_change':{'observed_facts':{'static_constants':{'before':{'BLOCK':32},'after':{'BLOCK':64}}}}}
 experience=make_experience(record,parent,candidate)
 assert experience['transformation']['kind']=='source_rewrite'
 assert experience['transformation']['requires_source_adaptation'] is True
 assert experience['reliable_gain_established'] is False


def frame():
 return pd.DataFrame([{'ID':0,'Kernel Name':'matmul',DURATION:990.,'sm__throughput.avg.pct_of_peak_sustained_elapsed':90.,'dram__throughput.avg.pct_of_peak_sustained_elapsed':10.}, {'ID':1,'Kernel Name':'reduce_any',DURATION:10.,'sm__throughput.avg.pct_of_peak_sustained_elapsed':1.,'dram__throughput.avg.pct_of_peak_sustained_elapsed':1.}])


def test_full_inventory_selects_duration_dominance_not_last_launch():
 m=attribute(frame(),capture_complete=True)
 assert len(m[RESERVED]['launches'])==2
 assert m[RESERVED]['selected_kernel']=='matmul'
 assert selected_metrics(m)['sm__throughput.avg.pct_of_peak_sustained_elapsed']==90
 from kernel_memory.state import build_state
 state=build_state('compute',[],m,'source',normalize=True)
 assert state['version']=='bottleneck-state-v3' and state['primary']=='compute'
 assert state['profile_scope']=='dominant_component_of_captured_invocation'
 assert state['profile_attribution']['kernel_names']==['matmul','reduce_any']


@pytest.mark.parametrize('failure',['incomplete','missing_duration','mixed'])
def test_ambiguous_or_incomplete_inventory_cannot_qualify_state(failure):
 f=frame()
 if failure=='missing_duration':f=f.drop(columns=DURATION)
 if failure=='mixed':f.loc[1,DURATION]=500
 m=attribute(f,capture_complete=failure!='incomplete')
 assert not selected_metrics(m)
 from kernel_memory.state import build_state
 assert build_state('compute',[],m,'source',normalize=True)['status']!='observed'


def test_launch_parser_retains_all_rows_and_excludes_units(tmp_path):
 p=tmp_path/'ncu.csv';p.write_text('warning\n"ID","Kernel Name","gpu__time_duration.sum"\n"","","nsecond"\n"0","main","900"\n"1","helper","10"\n')
 f=load_launches(p);assert len(f)==2 and list(f['Kernel Name'])==['main','helper']
 assert attribute(f,capture_complete=True)[RESERVED]['selected_kernel']=='main'


def case(role='implementation_case',task=1):
 return {'experience':{'task_id':task,'role':role,'transformation':{'kind':'tile_configuration','preconditions':{'required_primitives':['load','dot','store']}},'conditions':{'precision':'fp32_ieee_v2','invocation':'explicit-state-v1','profile_version':'launch-attribution-v1','inputs':[{'shape':[16,16]}],'module_parameters':{},'ops':['matmul']}}}


def test_transform_requires_implementation_compatibility_not_label_only():
 e=case()['experience'];target={**e['conditions'],'phase':'optimization','triton_primitives':['load','sum','store'],'tile_variables':['BLOCK']}
 assert not applicability(e,target)['eligible']
 target['triton_primitives'].append('dot')
 assert applicability(e,target)['eligible']
 target['profile_version']=None;assert not applicability(e,target)['eligible']


def test_diversity_limits_source_task_transform_and_negative_slots():
 items=[case(),case(),case('counterexample',2),case('counterexample',3),case(task=4)]
 chosen=diversify(items,3)
 assert [x['experience']['task_id'] for x in chosen]==[1,2,4]
 assert len(diversify([case('counterexample',2),case('counterexample',3)],3))==1


def test_adoption_can_reject_but_cannot_invent_sources_or_implementation():
 r={'memory_decision':{'decision':'reject_all','items':[{'source_id':'s','decision':'reject','reason':'wrong indexing','planned_change':''}]}}
 text='# MEMORY_DECISION_JSON: '+json.dumps(r)
 assert parse_decision(text,{'s'})['status']=='reported'
 assert parse_decision(text,{'other'})['status']=='invalid'
 r['memory_decision']['decision']='adapt';r['memory_decision']['items'][0]['decision']='adapt'
 assert parse_decision('```json\n'+json.dumps(r)+'\n```',{'s'})['status']=='invalid'
 assert parse_decision('code only',{'s'})['status']=='missing'
 assert parse_decision('```json\n{"memory_decision":{"decision":"adopt","items":null}}\n```',{'s'})['status']=='invalid'


def test_no_verified_strategy_from_single_measurement_or_replayed_session(tmp_path):
 e={'condition_sha256':'c','parent_sha256':'p','candidate_sha256':'a'}
 import hashlib
 evidence=[]
 for i in range(3):
  f=tmp_path/f'{i}.json';f.write_text(json.dumps({'condition_sha256':'c','parent_sha256':'p','candidate_sha256':'a','precision':'fp32_ieee_v2','semantic_passed':True,'session_id':str(i),'paired_alternating':True,'parent_samples_ms':[10,10,10],'candidate_samples_ms':[5,5,5]}));evidence.append({'artifact':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
 assert not promotion(e,evidence[:1])['reliable_gain_established']
 assert not promotion(e,[evidence[0]]*3)['reliable_gain_established']
 result=promotion(e,evidence);assert result['reliable_gain_established'] and result['status']=='verified_within_observed_conditions'
 assert result['condition_sha256']=='c'
 e['candidate_sha256']='wrong';assert not promotion(e,evidence)['reliable_gain_established']


def test_policies_and_profile_protocol_propagate_to_children(tmp_path,monkeypatch):
 monkeypatch.setenv("OPENAI_API_KEY","unit-test-placeholder")
 from kernelbench_runner.config import RunnerConfig
 from kernelbench_runner.runner import _child_memory_payload,_prepare_environment
 from kernel_memory.integration import make_memory_config
 cfg=RunnerConfig(experiment_name='x',memory_mode='continual',memory_protocol='quality-v5',memory_dir=str(tmp_path/'m'),memory_retrieval_policy='random',memory_retrieval_seed=1042)
 memory=cfg.memory_config();payload=_child_memory_payload(memory)
 restored=make_memory_config(payload)
 assert restored.retrieval_policy=='random' and restored.retrieval_seed==1042
 assert _prepare_environment(cfg)['KERNELAGENT_PROFILE_PROTOCOL']=='launch-attribution-v1'


def test_small_ablation_is_preregistered_independent_and_gated(tmp_path):
 from dataclasses import asdict
 from kernelbench_runner.config import RunnerConfig
 from scripts.prepare_memory_v5_ablation import prepare
 dataset=tmp_path/'kb';(dataset/'KernelBench/level1').mkdir(parents=True)
 cfg=RunnerConfig(kernelbench_path=str(dataset),candidate_count=4,search_budget=5,fair_comparison=True)
 template=tmp_path/'template.json';template.write_text(json.dumps(asdict(cfg)))
 plan=prepare(tmp_path/'ablation',template)
 assert not plan['full_run_allowed'] and len(plan['runs'])==27
 assert plan['memory_scope']=='per_run_empty' and not plan['shared_source_bank_import_allowed']
 caches=[]
 for r in plan['runs']:
  c=json.loads(Path(r['config']).read_text());assert not r['launch_allowed']
  assert c['candidate_count']==4 and c['search_budget']==5
  caches.append(c['response_cache_dir'])
 assert len(set(caches))==27
 memories=[]
 for r in plan['runs']:
  c=json.loads(Path(r['config']).read_text());assert c['memory_mode']=='continual' and c['memory_snapshot_dir'] is None
  assert c['task_ids']==sorted(c['task_ids'])
  assert Path(c['memory_dir'])==Path(c['output_root'])/c['experiment_name']/'memory'
  memories.append(c['memory_dir'])
 assert len(set(memories))==27
 assert set(plan['development_tasks']).isdisjoint(plan['transfer_tasks'])


def test_batchnorm_tile_case_is_not_a_convolution_tile_recipe():
 e=case()['experience'];e['transformation']['preconditions']={'required_primitives':['load','store','sum','sqrt'],'existing_tile_variables':['BLOCK_SIZE']}
 target={**e['conditions'],'phase':'optimization','triton_primitives':['load','store','dot'],'tile_variables':['BLOCK_H','BLOCK_W']}
 match=applicability(e,target)
 assert not match['eligible'] and 'dot_computation_skeleton_mismatch' in match['reasons']
 assert 'tile_role_adaptation_unknown' in match['reasons']


def test_v5_retrieval_log_keeps_actual_experience_and_applicability(tmp_path,monkeypatch):
 from kernel_memory.integration import MemoryBridge
 from kernel_memory.ownership import create_owner
 directory=tmp_path/'memory';directory.mkdir();create_owner(directory,'namespace-test','r')
 monkeypatch.setenv('KERNELAGENT_RUN_DIR',str(tmp_path));monkeypatch.setenv('KERNELAGENT_MEMORY_NAMESPACE_ID','namespace-test')
 item={'source_id':'s','experience':{'version':'quality-v5','task_id':1},'applicability':{'eligible':True}}
 monkeypatch.setattr('kernel_memory.integration.retrieve_measured',lambda *a,**k:([item],{}))
 monkeypatch.setattr('kernel_memory.integration.build_experience_context',lambda *a,**k:'[source_id=s]')
 bridge=MemoryBridge({'mode':'continual','protocol':'quality-v5','store_dir':str(directory),'task_id':2,'namespace_id':'namespace-test','run_id':'r'})
 bridge.build_context(bottleneck_category='compute')
 logged=bridge.retrieval_records[-1]['retrieved'][0]
 assert logged['experience']==item['experience'] and logged['applicability']==item['applicability']


def test_old_v5_log_fields_are_recovered_only_from_hash_pinned_rendered_source():
 import hashlib
 from scripts.audit_memory_v5 import rendered_metadata
 text=('CROSS-TASK EXPERIENCE quality-v5: conditional evidence\n'
       '[source_id=s] role=implementation_case; task=1\n'
       'applicability={"eligible":true}\n'
       'transformation_kind=tile; actual_change=observed\n')
 query={'prompt_context':text,'prompt_sha256':hashlib.sha256(text.encode()).hexdigest()}
 item=rendered_metadata(query,{'source_id':'s'})
 assert item['experience']['task_id']==1 and item['applicability']['eligible']
 assert 'conditions' not in item['experience'] # Do not invent omitted full records.
 with pytest.raises(ValueError):rendered_metadata(query,{'source_id':'invented'})
 with pytest.raises(ValueError):rendered_metadata(dict(query,prompt_context=text+'changed'),{'source_id':'s'})
 query['prompt_context']=text.replace('transformation_kind=tile; actual_change=observed','')
 query['prompt_sha256']=hashlib.sha256(query['prompt_context'].encode()).hexdigest()
 with pytest.raises(ValueError):rendered_metadata(query,{'source_id':'s'})
