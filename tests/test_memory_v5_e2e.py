import json
from pathlib import Path
import pytest
from scripts.prepare_memory_v5_e2e import prepare
from scripts.run_memory_v5_e2e import preflight_input


def make(tmp_path):
    template = Path(__file__).resolve().parents[1] / 'runs/memory_v5_online_isolated_semantic_v3_20261031/configs/generation_r01_normal.json'
    batch = tmp_path / 'campaign'
    prepare(batch, template)
    return batch


def test_independent_end_to_end_configs(tmp_path):
    batch = make(tmp_path)
    plan = json.loads((batch / 'plan.json').read_text())
    configs = [json.loads(Path(e['config']).read_text()) for e in plan['runs']]
    assert len(configs) == 18
    assert len({c['memory_dir'] for c in configs}) == 18
    assert len({c['response_cache_dir'] for c in configs}) == 18
    assert all(c['optimize'] and c['optimization_rounds'] == 3 and c['starting_kernel_root'] is None for c in configs)
    assert sum(len(c['task_ids']) for c in configs) == 180
    assert {c['random_seed'] for c in configs} == {3042,4042,5042,6042,7042,8042}
    assert preflight_input(batch)['full_run_allowed'] is False


def test_changed_review_config_rejected(tmp_path):
    batch = make(tmp_path)
    path = next((batch / 'configs').glob('*.json'))
    cfg = json.loads(path.read_text())
    cfg['starting_kernel_root'] = '/old/candidates'
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='changed'):
        preflight_input(batch)


def test_existing_batch_not_overwritten(tmp_path):
    batch = make(tmp_path)
    with pytest.raises(FileExistsError):
        prepare(batch, Path('unused'))
