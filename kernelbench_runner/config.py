"""Configuration for reproducible KernelAgent benchmark runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KERNELBENCH_ROOT = REPO_ROOT.parent / "KernelBench"


@dataclass
class RunnerConfig:
    experiment_name: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("l1_%Y%m%dT%H%M%SZ")
    )
    kernelbench_path: str = str(DEFAULT_KERNELBENCH_ROOT)
    output_root: str = str(REPO_ROOT / "runs")

    model: str = "gpt-5"
    api_base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"

    gpu_id: int = 0
    gpu_arch: list[str] = field(default_factory=lambda: ["Ampere"])
    cpu_worker_limit: int = 4
    candidate_count: int = 4
    search_budget: int = 5
    beam_width: int = 2

    random_seed: int = 42
    num_correct_trials: int = 5
    # Pin the evaluator's precision policy: False -> deterministic FP32
    # (torch.backends.*.allow_tf32 = False) so correctness is not confounded by
    # a hardware TF32 path.
    correctness_allow_tf32: bool = False
    benchmark_cache_policy: str = 'legacy'
    resume_prefix_dir: str | None = None
    # Verify generated kernels against the project evaluator's contract test
    # (seeded float32, allclose 1e-3, output dtype match) instead of an
    # LLM-generated test.
    generation_project_contract: bool = True
    fair_comparison: bool = False
    response_cache_dir: str | None = None
    llm_policy: str = "legacy"
    # Paired experiments: reuse fixed starting kernels instead of generating,
    # so optimization arms share identical starting points. Points at a
    # directory containing <NNN_task>/kernel_function.py (e.g. a prior seed
    # run's runs/<exp>/kernels directory). None disables reuse.
    starting_kernel_root: str | None = None
    benchmark_warmup_ms: float = 1000.0
    benchmark_rep_ms: float = 100.0
    generation_timeout_s: int = 1800
    llm_timeout_s: int = 1200
    agent_test_timeout_s: int = 300
    evaluation_timeout_s: int = 300

    task_ids: list[int] | None = None
    task_range: list[int] | None = None

    # Optional hardware-guided optimization stage (KernelAgent
    # OptimizationManager) run on the generated kernel before evaluation.
    optimize: bool = False
    optimization_strategy: str = "greedy"
    optimization_rounds: int = 3
    optimization_top_kernels: int = 2
    optimization_bottlenecks: int = 2
    optimization_max_no_improvement: int = 3
    optimization_timeout_s: int = 3600

    # Cross-task memory (off by default; off preserves legacy behavior).
    # mode: off | collect | frozen | continual.  See docs/MEMORY_INTEGRATION_NOTES.md.
    memory_mode: str = "off"
    memory_dir: str = str(REPO_ROOT / "memory")
    memory_snapshot_dir: str | None = None
    memory_snapshot_label: str | None = None
    memory_max_items: int = 3
    memory_prompt_budget_chars: int = 4000
    memory_include_failures: bool = True
    memory_allow_foreign_compat: bool = False
    memory_record_generation_traces: bool = False

    @classmethod
    def from_json(cls, path: Path) -> RunnerConfig:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Runner config must be a JSON object")
        # Accept old config files without misreading trial counts as Triton's
        # millisecond repetition budget. The new benchmark settings otherwise
        # take their current defaults.
        legacy_trials = data.pop("num_perf_trials", None)
        legacy_timing = data.pop("timing_method", None)
        if legacy_trials is not None or legacy_timing is not None:
            warnings.warn(
                "Ignoring legacy KernelBench timing settings; this run uses "
                "triton.testing.do_bench. Set benchmark_warmup_ms and "
                "benchmark_rep_ms to configure the current protocol.",
                stacklevel=2,
            )
        if legacy_timing not in (None, "cuda_event", "do_bench"):
            raise ValueError(
                "Legacy timing_method must be cuda_event or do_bench; "
                "the current evaluator uses triton.testing.do_bench"
            )
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"Unknown runner config keys: {', '.join(unknown)}")
        return cls(**data)

    def validate(self) -> None:
        if self.benchmark_cache_policy not in ('legacy', 'preallocate'):
            raise ValueError('benchmark_cache_policy must be legacy or preallocate')
        if self.llm_policy not in ('legacy', 'phase-v1'):
            raise ValueError('llm_policy must be legacy or phase-v1')
        if self.fair_comparison and (
            not self.response_cache_dir or self.correctness_allow_tf32
            or not self.generation_project_contract
        ):
            raise ValueError('fair_comparison requires response_cache_dir, FP32 reference, and project contract')
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", self.experiment_name):
            raise ValueError(
                "experiment_name must be 1–80 safe filename characters and "
                "start with a letter or digit"
            )
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env):
            raise ValueError("api_key_env must be an environment variable name")
        if self.gpu_id not in (0, 1, 2, 3):
            raise ValueError("gpu_id must be 0, 1, 2 or 3 for the four-GPU server allocation")
        if not 1 <= self.cpu_worker_limit <= 80:
            raise ValueError("cpu_worker_limit must be between 1 and 80")
        if not 1 <= self.candidate_count <= self.cpu_worker_limit:
            raise ValueError("candidate_count must be between 1 and cpu_worker_limit")
        if self.search_budget < 1 or self.beam_width < 1:
            raise ValueError("search_budget and beam_width must be positive")
        if self.num_correct_trials < 1:
            raise ValueError("correctness trial count must be positive")
        if (
            not math.isfinite(self.benchmark_warmup_ms)
            or not math.isfinite(self.benchmark_rep_ms)
            or self.benchmark_warmup_ms <= 0
            or self.benchmark_rep_ms <= 0
        ):
            raise ValueError("benchmark warmup and repetition budgets must be positive")
        if any(
            value < 1
            for value in (
                self.generation_timeout_s,
                self.llm_timeout_s,
                self.agent_test_timeout_s,
                self.evaluation_timeout_s,
            )
        ):
            raise ValueError("timeout values must be positive seconds")
        if not self.gpu_arch or any(not item.strip() for item in self.gpu_arch):
            raise ValueError("gpu_arch must contain at least one architecture name")
        if self.task_ids is not None:
            if not self.task_ids or any(task_id < 1 for task_id in self.task_ids):
                raise ValueError("task_ids must contain positive IDs")
            if len(set(self.task_ids)) != len(self.task_ids):
                raise ValueError("task_ids must not contain duplicates")
        if self.task_range is not None:
            if len(self.task_range) != 2:
                raise ValueError("task_range must be [start_id, end_id]")
            start, end = self.task_range
            if start < 1 or end < start:
                raise ValueError("task_range must be an inclusive positive ID range")
        if self.task_ids is not None and self.task_range is not None:
            raise ValueError("Choose task_ids or task_range, not both")
        if self.optimization_strategy not in ("greedy", "beam_search"):
            raise ValueError(
                "optimization_strategy must be 'greedy' or 'beam_search'"
            )
        if (
            self.optimization_rounds < 1
            or self.optimization_top_kernels < 1
            or self.optimization_bottlenecks < 1
            or self.optimization_max_no_improvement < 1
        ):
            raise ValueError("optimization round/search parameters must be positive")
        if self.optimization_timeout_s < 1:
            raise ValueError("optimization_timeout_s must be positive seconds")
        memory = self.memory_config()
        if memory is not None:
            memory.validate()

    def memory_config(self):
        """Return a :class:`kernel_memory.MemoryConfig` or ``None`` when off."""
        if (self.memory_mode or "off").strip().lower() == "off":
            return None
        from kernel_memory.store import MemoryConfig

        return MemoryConfig(
            mode=self.memory_mode,
            store_dir=self.memory_dir,
            snapshot_dir=self.memory_snapshot_dir,
            snapshot_label=self.memory_snapshot_label,
            max_items=self.memory_max_items,
            prompt_budget_chars=self.memory_prompt_budget_chars,
            include_failures=self.memory_include_failures,
            allow_foreign_compat=self.memory_allow_foreign_compat,
            record_generation_traces=self.memory_record_generation_traces,
        )

    def resolved_kernelbench_root(self) -> Path:
        root = Path(self.kernelbench_path).expanduser()
        if not root.is_absolute():
            root = REPO_ROOT / root
        root = root.resolve()
        if root.name == "KernelBench" and (root / "level1").is_dir():
            # Also accept the dataset directory for convenience.
            return root.parent
        return root

    def resolved_output_root(self) -> Path:
        root = Path(self.output_root).expanduser()
        if not root.is_absolute():
            root = REPO_ROOT / root
        return root.resolve()

    def public_dict(self) -> dict[str, Any]:
        """Return the run configuration; API key values are never stored here."""
        result = asdict(self)
        result["kernelbench_path"] = str(self.resolved_kernelbench_root())
        result["output_root"] = str(self.resolved_output_root())
        result["secret_policy"] = "API key value is read from api_key_env and is not serialized"
        return result
