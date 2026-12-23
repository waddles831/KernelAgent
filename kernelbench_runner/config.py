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
PROTECTED_RULE_ADOPTION = "protected-incumbent-v1"
PROTECTED_OPTIMIZER_ADOPTION = "protected-optimizer-continuation-v1"
COMMON_START_OPTIMIZER_ADOPTION = "common-start-optimizer-continuation-v1"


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
    common_start_aux_gpu_id: int | None = None
    common_start_extra_rounds: int = 1
    common_start_feedback_protocol: str = 'off'
    common_start_trial_protocol: str | None = None
    common_start_reuse_path: str | None = None
    common_start_reuse_sha256: str | None = None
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
    evaluation_protocol: str = 'legacy'
    resume_prefix_dir: str | None = None
    # Same-campaign infrastructure replacements, bound by the driver review.
    infrastructure_revalidation_manifest: str | None = None
    # Operational only: continue the same directory/namespace at a saved block
    # boundary. Never used to fork a new scientific trajectory.
    resume_in_place: bool = False
    pause_after_task_id: int | None = None
    # Verify generated kernels against the project evaluator's contract test
    # (seeded float32, allclose 1e-3, output dtype match) instead of an
    # LLM-generated test.
    generation_project_contract: bool = True
    generation_selection_protocol: str = 'legacy'
    memory_initial_source_protocol: str = 'off'
    memory_generation_anchor_protocol: str = 'off'
    generation_control_path: str | None = None
    generation_control_sha256: str | None = None
    generation_pair_cache_dir: str | None = None
    generation_pair_id: str | None = None
    optimization_pair_protocol: str = 'off'
    compiler_cache_protocol: str = 'legacy'
    fair_comparison: bool = False
    response_cache_dir: str | None = None
    invocation_protocol: str = "legacy"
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
    timeout_protocol: str = "auto"
    llm_retry_policy: str = "auto"
    llm_phase_timeouts_s: dict[str, float] = field(default_factory=dict)
    optimization_worker_timeout_s: float | None = None
    optimization_benchmark_timeout_s: float | None = None
    optimization_profile_timeout_s: float | None = None
    optimization_gpu_lock_timeout_s: float | None = None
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
    memory_retrieval_policy: str = "normal"
    memory_retrieval_seed: int = 42
    memory_protocol: str = "v1"
    memory_distillation_protocol: str = "off"
    memory_verified_rules: bool = False
    memory_verified_adoption_protocol: str | None = None
    memory_verified_baseline: dict[str, str] | list[dict[str, str]] | None = None
    campaign_stop_file: str | None = None
    transport_error_hold_file: str | None = None
    memory_semantic_selection_protocol: str = "off"
    memory_semantic_pool_protocol: str = "score-prefix-v1"
    memory_source_context_protocol: str = "off"
    memory_proposal_evidence_protocol: str = "off"
    memory_source_candidate_protocol: str = "off"
    memory_hypothesis_delivery: bool = True
    memory_hypothesis_control: str = 'linked'
    memory_namespace_id: str | None = None
    memory_mode: str = "off"
    memory_dir: str | None = None  # Allocated under the new run, never a shared fallback.
    memory_snapshot_dir: str | None = None
    memory_snapshot_label: str | None = None
    memory_max_items: int = 3
    memory_prompt_budget_chars: int = 4000
    memory_include_failures: bool = True
    memory_allow_foreign_compat: bool = False
    memory_record_generation_traces: bool = False
    # Explicit blocked-prequential schedule; held-out tasks never enter memory.
    memory_folds: list[list[int]] = field(default_factory=list)
    memory_held_out_ids: list[int] = field(default_factory=list)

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

    def validate_generation_isolation(self) -> None:
        """Reject historical generation treatments at the execution boundary."""
        if self.memory_initial_source_protocol != 'off' or self.memory_generation_anchor_protocol != 'off':
            raise ValueError('Initial generation cannot use cross-task memory or historical source slots')

    def validate(self) -> None:
        if self.resume_in_place and (not self.memory_folds or self.resume_prefix_dir):
            raise ValueError('In-place recovery requires blocked memory and no imported prefix')
        if self.pause_after_task_id is not None:
            from .resume_prefix import blocked_boundaries
            if (not self.memory_folds or type(self.pause_after_task_id) is not int
                    or self.pause_after_task_id not in blocked_boundaries(
                        self.task_ids or [], self.memory_folds, self.memory_held_out_ids)):
                raise ValueError('Pause task must end a complete prequential/held-out block')
        if self.memory_folds:
            source_ids = [t for fold in self.memory_folds for t in fold]
            schedule = source_ids + self.memory_held_out_ids
            if (not self.task_ids or any(not fold for fold in self.memory_folds)
                    or len(schedule) != len(set(schedule))
                    or set(schedule) != set(self.task_ids)
                    or len(self.task_ids) != len(set(self.task_ids))):
                raise ValueError('Blocked memory requires disjoint folds/held-out covering task_ids')
            positions = {t: i for i, t in enumerate(self.task_ids)}
            if any(fold != sorted(fold, key=positions.get) for fold in self.memory_folds):
                raise ValueError('Fold task order must match task_ids')
            for previous, following in zip(self.memory_folds, self.memory_folds[1:]):
                if max(positions[t] for t in previous) >= min(positions[t] for t in following):
                    raise ValueError('Blocked folds must complete in schedule order')
            if self.resume_prefix_dir and (self.memory_mode != 'off'
                    or self.memory_distillation_protocol != 'off'):
                raise ValueError('Blocked memory recovery requires off control without distillation')
            if self.memory_mode not in ('off', 'continual'):
                raise ValueError('Blocked memory requires private continual memory or off control')
        from utils.timeout_contract import validate as validate_timeouts
        validate_timeouts(self)
        if self.compiler_cache_protocol not in ('legacy', 'private-arm-v1'):
            raise ValueError('Unknown compiler cache protocol')
        if self.compiler_cache_protocol != 'legacy' and not self.fair_comparison:
            raise ValueError('Private compiler cache protocol requires fair comparison')
        if self.optimization_pair_protocol not in ('off', 'worker-phase-request-pair-v1'):
            raise ValueError('Unknown optimization pairing protocol')
        if self.optimization_pair_protocol != 'off' and (not self.optimize or not self.generation_pair_id):
            raise ValueError('Optimization pairing requires O-plus and an explicit generation pair scope')
        if bool(self.generation_pair_cache_dir) != bool(self.generation_pair_id):
            raise ValueError('Generation pair cache root and replicate ID must be specified together')
        if self.generation_pair_id and (self.generation_selection_protocol != 'timed-all-v1'
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', self.generation_pair_id)):
            raise ValueError('Paired draws require timed generation and a safe replicate ID')
        if self.generation_pair_id and self.llm_retry_policy not in ('single-attempt-v1', 'per-attempt-v1'):
            raise ValueError('Attested paired generation requires explicit bounded transport provenance')
        if self.memory_generation_anchor_protocol not in ('off', 'slot-zero-v1'):
            raise ValueError('Unknown memory generation anchor protocol')
        if self.memory_generation_anchor_protocol != 'off' and (
                self.generation_selection_protocol != 'timed-all-v1' or self.candidate_count < 2
                or self.memory_initial_source_protocol != 'off'):
            raise ValueError('Memory anchor requires timed generation with >=2 model slots and no source replacement')
        if bool(self.generation_control_path) != bool(self.generation_control_sha256):
            raise ValueError('Bounded generation policy path/hash must be specified together')
        if self.generation_control_path and (
            self.generation_selection_protocol != 'timed-all-v1' or self.llm_retry_policy != 'single-attempt-v1'
            or self.optimize or self.search_budget != 1
            or self.memory_semantic_selection_protocol != 'off' or self.memory_distillation_protocol != 'off'
        ):
            raise ValueError('Bounded generation currently requires timed-all single-attempt O-minus/search1 without paid memory helpers')
        if self.generation_control_path:
            from .generation_control import Control
            if Control(self.generation_control_path, self.generation_control_sha256).policy['gpu_id'] != self.gpu_id:
                raise ValueError('Control admission GPU differs from execution GPU')
        if self.llm_retry_policy == 'single-attempt-v1':
            from urllib.parse import urlparse
            if (not self.fair_comparison or self.llm_policy not in ('phase-v1', 'phase-v2')
                    or urlparse(self.api_base_url or '').hostname != 'api.deepseek.com'):
                raise ValueError('Single-attempt policy requires fair calibrated official DeepSeek endpoint')
        if bool(self.common_start_reuse_path) != bool(self.common_start_reuse_sha256):
            raise ValueError('Archived common starts require a manifest path and SHA256')
        if self.common_start_reuse_path and (
            self.memory_verified_adoption_protocol != COMMON_START_OPTIMIZER_ADOPTION
            or self.generation_control_path or self.resume_prefix_dir
        ):
            raise ValueError('Archived per-task starts require common-start paired optimization')
        if self.generation_selection_protocol not in ('legacy', 'timed-all-v1'):
            raise ValueError('Unknown generation selection protocol')
        if self.memory_initial_source_protocol not in ('off', 'initial-source-slot-v1'):
            raise ValueError('Unknown initial source protocol')
        if self.generation_selection_protocol == 'timed-all-v1' and (
            not self.fair_comparison or self.evaluation_protocol != 'semantic-v3'
            or self.invocation_protocol != 'explicit-state-v1' or self.llm_policy != 'phase-v2'
            or self.starting_kernel_root is not None or not self.generation_project_contract
            or self.correctness_allow_tf32 or not self.memory_record_generation_traces
        ):
            raise ValueError('Timed generation requires fresh fair semantic-v3 explicit-state-v1 phase-v2 with generation traces')
        if self.memory_initial_source_protocol != 'off' and (
            self.generation_selection_protocol != 'timed-all-v1'
            or self.memory_mode != 'continual' or self.memory_protocol != 'quality-v5'
            or self.memory_retrieval_policy != 'normal' or self.candidate_count < 2
            or self.memory_source_candidate_protocol != 'off'
        ):
            raise ValueError('Initial source requires timed-all normal continual quality-v5, independent model slots and no optimizer source slot')
        if self.memory_mode=='frozen' or self.memory_snapshot_dir:
            raise ValueError('Each experiment owns an initially empty online memory; external snapshots are not runtime inputs')
        if self.evaluation_protocol not in ('legacy', 'semantic-v2', 'semantic-v3'):
            raise ValueError('evaluation_protocol must be legacy, semantic-v2 or semantic-v3')
        if self.evaluation_protocol in ('semantic-v2','semantic-v3') and (not self.generation_project_contract or self.correctness_allow_tf32):
            raise ValueError('semantic-v2 requires shared project verification and FP32 IEEE')
        if self.evaluation_protocol in ('semantic-v2','semantic-v3') and self.memory_mode != 'off' and self.memory_protocol not in ('quality-v4','quality-v5'):
            raise ValueError('semantic-v2 memory requires quality-v4 contract-aware retrieval')
        if self.evaluation_protocol in ('semantic-v2','semantic-v3') and self.num_correct_trials < 3:
            raise ValueError('semantic-v2 requires at least three correctness trials')
        if self.benchmark_cache_policy not in ('legacy', 'preallocate'):
            raise ValueError('benchmark_cache_policy must be legacy or preallocate')
        if self.evaluation_protocol=='semantic-v3' and self.num_correct_trials<5:
            raise ValueError('semantic-v3 requires at least five correctness trials')
        if self.invocation_protocol not in ('legacy','explicit-state-v1'):
            raise ValueError('Unknown invocation_protocol')
        if self.invocation_protocol=='explicit-state-v1' and (self.evaluation_protocol not in ('semantic-v2','semantic-v3') or not self.fair_comparison):
            raise ValueError('explicit-state-v1 requires semantic-v2 fair comparison')
        if self.llm_policy not in ('legacy', 'phase-v1','phase-v2'):
            raise ValueError('llm_policy must be legacy, phase-v1 or phase-v2')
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
        if type(self.memory_verified_rules) is not bool:
            raise ValueError('Executable memory flag must be boolean')
        protected_optimizers = (PROTECTED_OPTIMIZER_ADOPTION, COMMON_START_OPTIMIZER_ADOPTION)
        if self.memory_verified_adoption_protocol not in (None, PROTECTED_RULE_ADOPTION, *protected_optimizers):
            raise ValueError('Unknown verified-rule adoption protocol')
        if self.memory_verified_adoption_protocol == PROTECTED_RULE_ADOPTION and not self.memory_verified_rules:
            raise ValueError('Protected adoption requires executable memory')
        if self.memory_verified_adoption_protocol in protected_optimizers and (
                not self.optimize or self.optimization_strategy != 'greedy'
                or not self.memory_folds or self.memory_mode not in ('off', 'continual')
                or self.evaluation_protocol != 'semantic-v3' or self.invocation_protocol != 'explicit-state-v1'
                or self.memory_verified_rules or self.memory_source_candidate_protocol != 'off'
                or self.memory_mode == 'continual' and self.memory_distillation_protocol == 'off'):
            raise ValueError('Protected optimizer continuation requires blocked paired O+ and semantic-v3')
        if self.memory_verified_adoption_protocol == COMMON_START_OPTIMIZER_ADOPTION and (
                self.memory_mode != 'continual' or not self.fair_comparison
                or self.optimization_pair_protocol != 'worker-phase-request-pair-v1'):
            raise ValueError('Common-start continuation requires blocked continual memory and paired optimization')
        if (type(self.common_start_extra_rounds) is not int or self.common_start_extra_rounds not in (1, 2)
                or self.common_start_extra_rounds == 2
                and (self.memory_verified_adoption_protocol != COMMON_START_OPTIMIZER_ADOPTION
                     or self.optimization_max_no_improvement < 2)):
            raise ValueError('Two extra rounds require common-start optimization without a one-round plateau stop')
        if (self.common_start_feedback_protocol not in ('off', 'shared-code-feedback-v1')
                or self.common_start_feedback_protocol != 'off'
                and self.common_start_extra_rounds != 2 and self.common_start_trial_protocol is None):
            raise ValueError('Shared code feedback requires two common-start rounds or a literal trial')
        if self.common_start_trial_protocol not in (None, 'literal-proposal-v1'):
            raise ValueError('Unknown common-start trial protocol')
        if self.common_start_trial_protocol and (
                self.memory_verified_adoption_protocol != COMMON_START_OPTIMIZER_ADOPTION
                or self.common_start_extra_rounds != 1
                or self.memory_source_context_protocol != 'mechanism-first-v3'):
            raise ValueError('A literal trial requires one common-start round and guarded adaptation')
        aux = self.common_start_aux_gpu_id
        if aux is not None and (self.memory_verified_adoption_protocol != COMMON_START_OPTIMIZER_ADOPTION
                or type(aux) is not int or aux < 0 or aux == self.gpu_id
                or not self.task_ids or len(self.memory_folds) < 2):
            raise ValueError('An auxiliary search card requires a distinct device and a staged common start')
        if self.memory_verified_baseline is not None:
            baseline = self.memory_verified_baseline
            entries = baseline if isinstance(baseline, list) else [baseline]
            if (not self.memory_verified_rules or not entries
                    or isinstance(baseline, list) and self.memory_verified_adoption_protocol != PROTECTED_RULE_ADOPTION
                    or any(not isinstance(entry, dict) or set(entry) != {'path', 'sha256'}
                           or not all(isinstance(v, str) and v for v in entry.values()) for entry in entries)):
                raise ValueError('A frozen verified baseline requires executable memory and bound snapshots')
        if self.memory_verified_rules and (
            not self.optimize or self.optimization_strategy != 'greedy'
            or not self.memory_folds or not self.memory_held_out_ids
            or self.memory_mode != 'continual' or self.memory_protocol != 'quality-v5'
            or self.evaluation_protocol != 'semantic-v3' or self.invocation_protocol != 'explicit-state-v1'
            or self.memory_distillation_protocol == 'off'
            or self.memory_semantic_selection_protocol != 'off' or self.memory_source_candidate_protocol != 'off'
            or self.optimization_pair_protocol != 'off'
        ):
            raise ValueError('Executable memory requires blocked quality-v5, O+ greedy, distillation and semantic-v3')
        if self.memory_distillation_protocol not in ('off', 'mechanism-hypothesis-v3', 'mechanism-facts-v1'):
            raise ValueError('Unknown memory distillation protocol')
        if not isinstance(self.memory_hypothesis_delivery, bool):
            raise ValueError('memory_hypothesis_delivery must be boolean')
        if self.memory_hypothesis_control not in ('linked', 'shuffled'):
            raise ValueError('Unknown memory hypothesis control')
        if self.memory_hypothesis_control != 'linked' and (
                self.memory_distillation_protocol == 'off' or not self.memory_hypothesis_delivery
                or self.memory_protocol != 'quality-v5' or self.memory_mode != 'continual'):
            raise ValueError('Shuffled hypotheses require active owned automatic distillation/delivery')
        if self.memory_proposal_evidence_protocol not in ('off', 'parent-relative-v1'):
            raise ValueError('Unknown proposal evidence protocol')
        from kernel_memory.source_context import ADAPTATION_PROTOCOLS, PROTOCOLS
        if (self.memory_source_context_protocol in ADAPTATION_PROTOCOLS
                and self.memory_proposal_evidence_protocol != 'parent-relative-v1'):
            raise ValueError('Target adaptation requires parent-relative evidence')
        if self.memory_proposal_evidence_protocol != 'off' and self.memory_source_context_protocol not in PROTOCOLS:
            raise ValueError('Parent-relative evidence requires a selected source context')
        if self.memory_source_context_protocol not in ('off', *PROTOCOLS):
            raise ValueError('Unknown source context protocol')
        if self.memory_source_context_protocol != 'off' and (
            self.memory_semantic_selection_protocol != 'semantic-applicability-v5'
            or self.memory_retrieval_policy != 'normal' or self.memory_protocol != 'quality-v5'
            or self.memory_mode != 'continual' or self.evaluation_protocol != 'semantic-v3'
            or self.invocation_protocol != 'explicit-state-v1' or self.llm_policy != 'phase-v2'
            or type(self.memory_prompt_budget_chars) is not int or self.memory_prompt_budget_chars <= 0
        ):
            raise ValueError('Complete source context requires normal continual semantic-v5 and a positive context cap')
        if self.memory_source_candidate_protocol not in ('off', 'source-slot-v1'):
            raise ValueError('Unknown executable-source candidate protocol')
        if self.memory_source_candidate_protocol != 'off' and (
            not self.optimize or self.optimization_strategy != 'greedy'
            or self.memory_mode != 'continual' or self.memory_protocol != 'quality-v5'
            or self.memory_retrieval_policy != 'normal' or self.evaluation_protocol != 'semantic-v3'
            or self.invocation_protocol != 'explicit-state-v1' or self.llm_policy != 'phase-v2'
        ):
            raise ValueError('Source slot requires greedy O+ continual normal quality-v5 semantic-v3 explicit-state-v1 phase-v2')
        if self.memory_semantic_pool_protocol not in ('score-prefix-v1', 'final-and-change-v1'):
            raise ValueError('Unknown semantic candidate pool protocol')
        if self.memory_semantic_pool_protocol != 'score-prefix-v1' and (
            self.memory_semantic_selection_protocol not in ('semantic-applicability-v3', 'semantic-applicability-v4', 'semantic-applicability-v5')
            or self.memory_retrieval_policy != 'normal'
        ):
            raise ValueError('Source contrasts require normal semantic selection v3/v4/v5')
        if self.memory_semantic_selection_protocol not in ('off', 'semantic-applicability-v1', 'semantic-applicability-v2', 'semantic-applicability-v3', 'semantic-applicability-v4', 'semantic-applicability-v5'):
            raise ValueError('Unknown memory semantic selection protocol')
        if self.memory_semantic_selection_protocol != 'off' and (
            self.memory_protocol != 'quality-v5' or self.memory_mode != 'continual'
            or self.evaluation_protocol != 'semantic-v3' or self.llm_policy != 'phase-v2'
        ):
            raise ValueError('Semantic selection requires continual quality-v5 semantic-v3 phase-v2 memory')
        if self.memory_distillation_protocol != 'off' and (
            self.memory_protocol != 'quality-v5' or self.memory_mode not in ('collect', 'continual')
            or self.evaluation_protocol != 'semantic-v3' or self.llm_policy != 'phase-v2'
        ):
            raise ValueError('Distillation requires private quality-v5 semantic-v3 phase-v2 memory')
        if memory is not None:
            memory.validate()

    def memory_config(self):
        """Return a :class:`kernel_memory.MemoryConfig` or ``None`` when off."""
        if (self.memory_mode or "off").strip().lower() == "off":
            return None
        from kernel_memory.store import MemoryConfig

        return MemoryConfig(
            protocol=self.memory_protocol,
            namespace_id=self.memory_namespace_id,
            retrieval_policy=self.memory_retrieval_policy, retrieval_seed=self.memory_retrieval_seed,
            mode=self.memory_mode,
            store_dir=self.memory_dir,
            snapshot_dir=self.memory_snapshot_dir,
            snapshot_label=self.memory_snapshot_label,
            max_items=self.memory_max_items,
            prompt_budget_chars=self.memory_prompt_budget_chars,
            include_failures=self.memory_include_failures,
            allow_foreign_compat=self.memory_allow_foreign_compat,
            record_generation_traces=self.memory_record_generation_traces,
            extra={'distillation_protocol': self.memory_distillation_protocol,
                   'request_retry_policy': 'single-attempt-v1' if self.llm_retry_policy == 'single-attempt-v1' else 'per-attempt-v1',
                   'semantic_selection_protocol': self.memory_semantic_selection_protocol,
                   'semantic_pool_protocol': self.memory_semantic_pool_protocol,
                   'proposal_evidence_protocol': self.memory_proposal_evidence_protocol,
                   'source_context_protocol': self.memory_source_context_protocol,
                   'source_candidate_protocol': self.memory_source_candidate_protocol,
                   'hypothesis_delivery': self.memory_hypothesis_delivery,
                   'hypothesis_control': self.memory_hypothesis_control,
                   'transport_error_hold_file': self.transport_error_hold_file,
                   'model': self.model, 'api_key_env': self.api_key_env,
                   'response_cache_dir': self.response_cache_dir,
                   **({'control_path': self.generation_control_path,
                       'control_sha256': self.generation_control_sha256} if self.generation_control_path else {}),
                   'api_base_url': self.api_base_url},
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
