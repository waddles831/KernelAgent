from scripts.audit_memory_quality_run import semantic_evidence_issues

STRICT = {'evaluation_protocol': 'semantic-v2'}


def record(**extra):
    return dict(record_id='a', verification_contract='semantic-v2',
                verification_passed=True, verification_test_sha256='abc',
                phase='optimization', correctness_status='internal_passed', **extra)


def test_strict_positive_requires_actual_test_proof():
    a=record()
    assert not semantic_evidence_issues(STRICT, [], [a], [], [])
    a.pop('verification_test_sha256')
    assert 'missing_semantic_test_hash' in semantic_evidence_issues(STRICT, [], [a], [], [])
    a['verification_passed']=False
    assert 'missing_semantic_pass' in semantic_evidence_issues(STRICT, [], [a], [], [])


def test_legacy_unchanged_and_negative_evidence_preserved():
    assert not semantic_evidence_issues({}, [{}], [{}], [{}], [{}])
    a=record()
    a.update(verification_passed=False, correctness_status='incorrect')
    a.pop('verification_test_sha256')
    assert not semantic_evidence_issues(STRICT, [], [a], [], [])


def test_strict_query_and_retrieved_sources_independently_checked():
    a=record()
    q={'query_task_features': {'verification_contract':'semantic-v2'},
       'retrieved':[{'source_id':'a','evidence_ids':['a'],'kind':'attempt'}]}
    assert not semantic_evidence_issues(STRICT, [], [a], [], [q])
    a.pop('verification_contract')
    assert 'unqualified_semantic_evidence' in semantic_evidence_issues(STRICT, [], [a], [], [q])
    q['query_task_features']={}
    assert 'unqualified_semantic_query' in semantic_evidence_issues(STRICT, [], [], [], [q])


def test_summary_cannot_promote_unverified_support():
    a=record()
    s={'summary_id':'s','verification_contract':'semantic-v2',
       'verification_passed':True,'support_ids':['a']}
    assert not semantic_evidence_issues(STRICT, [], [a], [s], [])
    a['verification_passed']=False
    assert 'unqualified_semantic_summary_support' in semantic_evidence_issues(STRICT, [], [a], [s], [])
    s['verification_passed']=False
    a['correctness_status']='incorrect'
    assert not semantic_evidence_issues(STRICT, [], [a], [s], [])
    q={'query_task_features':{'verification_contract':'semantic-v2'},
       'retrieved':[{'source_id':'s','kind':'summary'}]}
    assert 'unqualified_semantic_summary_retrieved' in semantic_evidence_issues(STRICT, [], [a], [s], [q])


def test_empty_generation_failure_archived_without_forging_verification():
    a={'record_id':'empty','phase':'optimization','correctness_status':'internal_failed',
       'provenance':{'failure_stage':'generation'},'measurement':{'available':False}}
    assert not semantic_evidence_issues(STRICT, [], [a], [], [])
    q={'query_task_features':{'verification_contract':'semantic-v2'},
       'retrieved':[{'source_id':'empty','kind':'attempt','evidence_ids':['empty']}]}
    assert 'unqualified_semantic_evidence' in semantic_evidence_issues(STRICT, [], [a], [], [q])
    a['measurement']['available']=True
    assert 'unqualified_semantic_evidence' in semantic_evidence_issues(STRICT, [], [a], [], [])


def test_code_free_failed_task_is_archived_but_cannot_be_retrieved():
    r={'kind':'task_result','record_id':'failed_task','correctness_status':'generation_failed',
       'artifacts':{'kernel_function':''},'measurement':{'available':False}}
    assert not semantic_evidence_issues(STRICT,[r],[],[],[])
    q={'query_task_features':{'verification_contract':'semantic-v2'},
       'retrieved':[{'source_id':'failed_task','kind':'task_result','evidence_ids':['failed_task']}]}
    assert 'unqualified_semantic_evidence' in semantic_evidence_issues(STRICT,[r],[],[],[q])
