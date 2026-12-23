import hashlib
import json

import pytest

from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
from scripts.analyze_frozen_factor_pairs import analyze


def study(tmp_path, *, failed_last=False, duplicate=False):
    parent=tmp_path/'parent.py';parent.write_text('parent')
    candidate=tmp_path/'candidate.py';candidate.write_text('candidate')
    problem=tmp_path/'problem.py';problem.write_text('problem')
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest={'parent':str(parent),'parent_sha256':sha(parent),'problem':str(problem),
              'problem_sha256':sha(problem),'condition_sha256':'condition',
              'variants':[{'name':'loop_dynamic','factors':['loop_dynamic'],
                           'candidate':str(candidate),'candidate_sha256':sha(candidate)}],
              'schedule':[{'block':block,'seed':100+block,'variant':'loop_dynamic'} for block in (1,2,3)],
              'limits':'diagnostic only','memory_policy':'no memory writes'}
    results=[]
    for block in (1,2,3):
        log=tmp_path/f'{block}.log';log.write_text('PASS: semantic-v3')
        output=tmp_path/f'{block}.json'
        payload={'session_id':'same' if duplicate else str(block),
                 'parent_sha256':sha(parent),'candidate_sha256':sha(candidate),
                 'condition_sha256':'condition','seed':100+block,'semantic_passed':True,
                 'evaluation_protocol':'semantic-v3','verification_implementation_sha256':IMPLEMENTATION_SHA256,
                 'precision':'fp32_ieee_v2','paired_alternating':True,'memory_namespace_id':None,
                 'checks':{'parent':{'passed':True,'log':str(log),'sha256':sha(log)},
                           'candidate':{'passed':True,'log':str(log),'sha256':sha(log)}},
                 'parent_samples_ms':[2,2,2],'candidate_samples_ms':[1,1,1]}
        output.write_text(json.dumps(payload))
        results.append({'block':block,'seed':100+block,'variant':'loop_dynamic',
                        'exit_code':1 if failed_last and block==3 else 0,'output':str(output)})
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    (tmp_path/'progress.json').write_text(json.dumps({'results':results}))


def test_failed_process_retained_in_planned_coverage_not_replaced(tmp_path):
    study(tmp_path,failed_last=True)
    report=analyze(tmp_path)
    assert report['complete'] and report['planned_sessions']==3
    assert report['audited_valid_sessions']==2 and len(report['failures'])==1
    row=report['variants'][0]
    assert row['planned']==3 and row['valid']==2 and row['geomean']==2
    assert row['log_t_interval_95'] is None


def test_duplicate_process_identity_cannot_count_as_independent_repeat(tmp_path):
    study(tmp_path,duplicate=True)
    with pytest.raises(ValueError,match='Duplicate session'):
        analyze(tmp_path)
