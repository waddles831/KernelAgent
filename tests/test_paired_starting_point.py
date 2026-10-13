"""Paired-experiment starting-kernel reuse (CPU-only)."""

from __future__ import annotations

from pathlib import Path

from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.runner import _resolve_starting_kernel


def test_resolve_starting_kernel(tmp_path: Path):
    root = tmp_path / "kernels"
    key = "040_40_LayerNorm"
    (root / key).mkdir(parents=True)
    (root / key / "kernel_function.py").write_text(
        "def kernel_function(*args): return args[0]\n", encoding="utf-8"
    )
    problem = tmp_path / "40_LayerNorm.py"
    problem.write_text("# problem\n", encoding="utf-8")

    config = RunnerConfig(starting_kernel_root=str(root))
    resolved = _resolve_starting_kernel(config, 40, problem)
    assert resolved is not None
    assert Path(resolved).name == "kernel_function.py"

    # Missing task -> None (falls back to generation).
    assert _resolve_starting_kernel(config, 99, tmp_path / "99_x.py") is None
    # Disabled by default.
    assert _resolve_starting_kernel(RunnerConfig(), 40, problem) is None


def test_starting_kernel_root_config_default_and_cli():
    from kernelbench_runner.cli import _parser

    assert RunnerConfig().starting_kernel_root is None
    args = _parser().parse_args(["--starting-kernel-root", "/tmp/start"])
    assert args.starting_kernel_root == "/tmp/start"
