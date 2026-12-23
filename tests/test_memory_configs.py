"""Validate the shipped memory experiment configs (CPU-only, no execution)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kernelbench_runner.config import RunnerConfig

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
_CONFIGS = sorted(_CONFIG_DIR.glob("memory_*.json"))

# Memory is built from these source tasks for the frozen/unseen arms; the
# evaluation tasks must be disjoint so "unseen" is honest.
_SOURCE_TASKS = {2, 36, 63, 94, 98}
_BASELINE_TASKS = {1, 40, 50, 88, 95}
_EVAL_TASKS = {1, 40, 88}


@pytest.mark.parametrize("path", _CONFIGS, ids=[p.name for p in _CONFIGS])
def test_memory_configs_parse_and_validate(path: Path):
    assert path.exists()
    config = RunnerConfig.from_json(path)
    if config.memory_mode=='frozen':
        with pytest.raises(ValueError,match='initially empty'):config.validate()
        return  # Archived snapshot experiments are inspectable, no longer runnable.
    config.validate()
    if "continual_retest" in path.name:
        assert config.memory_mode == "continual"
        assert set(config.task_ids or []) == _BASELINE_TASKS
    if "frozen_unseen_eval" in path.name:
        assert config.memory_mode == "frozen"
        assert config.memory_snapshot_dir
        assert set(config.task_ids or []) == _EVAL_TASKS
    if "control_off" in path.name:
        assert config.memory_config() is None
        assert set(config.task_ids or []) == _EVAL_TASKS
    if "gen_frozen" in path.name:
        assert config.optimize is False
        assert config.memory_mode == "frozen"
        assert config.memory_snapshot_dir
        assert set(config.task_ids or []) == _EVAL_TASKS
    if "gen_off" in path.name:
        assert config.optimize is False
        assert config.memory_config() is None
        assert set(config.task_ids or []) == _EVAL_TASKS
    # Evaluation tasks must not appear in the source (built) task set.
    if {"control_off", "frozen_unseen_eval", "gen_off", "gen_frozen"} & {
        path.stem.replace("memory_", "")
    }:
        assert not set(config.task_ids or []) & _SOURCE_TASKS


def test_source_and_eval_sets_are_disjoint():
    names = {p.name: RunnerConfig.from_json(p) for p in _CONFIGS}
    source = set(names["memory_source_collect.json"].task_ids or [])
    control = set(names["memory_control_off.json"].task_ids or [])
    frozen = set(names["memory_frozen_unseen_eval.json"].task_ids or [])
    assert control == frozen
    assert not control & source
    assert source == _SOURCE_TASKS
