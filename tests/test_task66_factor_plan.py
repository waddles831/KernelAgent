import hashlib
import json
from pathlib import Path

import pytest

from scripts.prepare_task66_factors import prepare


def source_study(tmp_path, ambiguous=False):
    parent = '''def kernel_function(x):
    BLOCK_N = 128
    BLOCK_K = 64
    HiWi = Hi * Wi
    DiHiWi = Di * Hi * Wi
    for k_start in tl.static_range(0, K, BLOCK_K):
        pass
    launch(num_warps=8, num_stages=2)
'''
    if ambiguous:parent+='    BLOCK_N = 128\n'
    candidate=parent.replace('tl.static_range(0, K, BLOCK_K)','range(0, K, BLOCK_K)').replace(
        'BLOCK_N = 128','BLOCK_N = 64').replace('BLOCK_K = 64','BLOCK_K = 32').replace(
        'num_warps=8','num_warps=4').replace('num_stages=2','num_stages=3').replace(
        'DiHiWi = Di * Hi * Wi','DiHiWi = Di * HiWi')
    folder=tmp_path/'source';folder.mkdir()
    for name,text in [('parent',parent),('candidate',candidate),('problem','class Model: pass')]:
        (folder/(name+'.py')).write_text(text)
    pair={'task_id':66,'selection':'largest_gain','condition_sha256':'a'*64}
    for name in ('parent','candidate','problem'):
        path=folder/(name+'.py');pair[name]=str(path)
        if name!='problem':pair[name+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (folder/'manifest.json').write_text(json.dumps({'pairs':[pair]}))
    return folder


def test_factor_schedule_covers_all_variants_in_each_independent_block(tmp_path):
    source=source_study(tmp_path)
    manifest=prepare(tmp_path/'study',source)
    names={row['name'] for row in manifest['variants']}
    assert len(names)==8 and manifest['planned_sessions']==24
    for block in (1,2,3):
        rows=[row for row in manifest['schedule'] if row['block']==block]
        assert len(rows)==8 and {row['variant'] for row in rows}==names
        assert len({row['seed'] for row in rows})==1
    for row in manifest['variants']:
        assert hashlib.sha256(Path(row['candidate']).read_bytes()).hexdigest()==row['candidate_sha256']


def test_ambiguous_source_edit_is_rejected_before_preparing_experiment(tmp_path):
    source=source_study(tmp_path,ambiguous=True)
    with pytest.raises(ValueError,match='Ambiguous'):
        prepare(tmp_path/'study',source)
    assert not (tmp_path/'study').exists()
