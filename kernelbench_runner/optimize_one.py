"""Run KernelAgent's hardware-guided optimizer on one generated kernel.

This is the optional optimization stage of the benchmark runner.  It takes the
``kernel_function`` produced by generation, runs the project's
``OptimizationManager`` (beam search / greedy over LLM-proposed refinements),
and writes the best kernel it found.  Correctness is gated with the same
``ModelNew`` adapter convention used by :mod:`kernelbench_runner.evaluate_one`,
so an optimized kernel is only kept when it still matches the task's ``Model``.
"""

from __future__ import annotations

import argparse
import json
import math
import hashlib
from pathlib import Path
from typing import Any

from .config import REPO_ROOT


def optimization_effect(initial_source, best_source, initial_ms, best_ms):
    """Separate stage completion, source changes and measured internal gain."""
    def positive(value):
        return isinstance(value, (float, int)) and math.isfinite(value) and value > 0
    available = positive(initial_ms) and positive(best_ms)
    changed = bool(best_source) and best_source != initial_source
    ratio = initial_ms / best_ms if available else None
    return {'kernel_changed': changed,
            'optimizer_speedup_vs_initial': ratio,
            'runtime_improved': bool(changed and ratio is not None and ratio > 1),
            'improvement_timing_scope': 'optimizer_internal_not_final_evaluation',
            'initial_kernel_sha256': hashlib.sha256(initial_source.encode()).hexdigest(),
            'best_kernel_sha256': hashlib.sha256(best_source.encode()).hexdigest() if best_source else None}


_TEST_TEMPLATE = r'''
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, __REPO_ROOT__)

from kernelbench_runner.adapter import wrap_kernel_as_modelnew

import problem


def _seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(value, device):
    if torch.is_tensor(value):
        value = value.to(device=device)
        if value.is_floating_point():
            value = value.to(dtype=torch.float32)
        return value
    if isinstance(value, (tuple, list)):
        return type(value)(_to_device(item, device) for item in value)
    return value


def main():
    device = torch.device("cuda")
    seed = 0
    get_init_inputs = getattr(problem, "get_init_inputs", lambda: [])
    init_inputs = _to_device(get_init_inputs(), device)

    with open("problem.py", encoding="utf-8") as handle:
        reference_source = handle.read()
    with open("kernel.py", encoding="utf-8") as handle:
        kernel_source = handle.read()
    import os
    if os.environ.get('KERNELAGENT_FAIR_COMPARISON') == '1':
        from kernelbench_runner.fairness import check_candidate_file
        check_candidate_file('kernel.py')

    _seed_all(seed)
    reference_model = problem.Model(*init_inputs).to(device=device, dtype=torch.float32)
    reference_model.eval()

    namespace = {}
    wrapped = wrap_kernel_as_modelnew(reference_source, kernel_source)
    modelnew_file = Path("ModelNew_generated.py")
    modelnew_file.write_text(wrapped, encoding="utf-8")
    import importlib.util

    spec = importlib.util.spec_from_file_location("ModelNew_generated", modelnew_file)
    modelnew_module = importlib.util.module_from_spec(spec)
    sys.modules["ModelNew_generated"] = modelnew_module
    spec.loader.exec_module(modelnew_module)
    _seed_all(seed)
    candidate_model = modelnew_module.ModelNew(*init_inputs).to(
        device=device, dtype=torch.float32
    )
    candidate_model.eval()

    inputs = [_to_device(item, device) for item in problem.get_inputs()]
    with torch.inference_mode():
        expected = reference_model(*inputs)
        actual = candidate_model(*inputs)

    if actual is None:
        actual = inputs[0]

    if not torch.is_tensor(expected) or not torch.is_tensor(actual):
        print("FAIL: non-tensor outputs")
        return 1
    if tuple(expected.shape) != tuple(actual.shape):
        print(f"FAIL: shape {tuple(actual.shape)} != {tuple(expected.shape)}")
        return 1
    if expected.is_floating_point() or actual.is_floating_point():
        exp = expected.to(torch.float32)
        act = actual.to(torch.float32)
        if not torch.allclose(exp, act, rtol=1e-3, atol=1e-3):
            print(f"FAIL: max diff {(exp - act).abs().max().item()}")
            return 1
    elif not torch.equal(expected, actual):
        print("FAIL: integer/bool outputs differ")
        return 1

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_test_source(problem_source: str | None = None, *, seed: int = 42) -> str:
    """Use the generation contract for opt-in experiments, including CPU compare.

    Supplying source avoids a second independently maintained test protocol.
    The no-argument form remains available for legacy callers.
    """
    if problem_source is not None:
        from .project_test import build_kernelagent_test_source
        return build_kernelagent_test_source(problem_source, seed=seed)
    return _TEST_TEMPLATE.replace("__REPO_ROOT__", repr(str(REPO_ROOT)))


def _detect_gpu_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None


def _detect_environment(model: str, gpu_arch: list[str]) -> dict[str, Any]:
    """Toolchain fingerprint for memory compatibility (unknown stays None)."""
    gpu_name = torch_version = triton_version = cuda_version = None
    torch_version = None
    try:
        import torch

        torch_version = getattr(torch, "__version__", None)
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import triton

        triton_version = getattr(triton, "__version__", None)
    except Exception:
        pass
    from kernel_memory.integration import build_compatibility

    return build_compatibility(
        gpu_name=gpu_name,
        torch_version=torch_version,
        triton_version=triton_version,
        cuda_version=cuda_version,
        gpu_arch=gpu_arch,
        model=model,
    )


def _build_memory_config(args: argparse.Namespace) -> dict[str, Any] | None:
    """Load the user memory config and augment it with task/run context."""
    if not args.memory_config:
        return None
    path = Path(args.memory_config)
    if not path.exists():
        raise ValueError('Requested run-memory configuration does not exist')
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('Invalid requested run-memory configuration') from exc
    if not isinstance(payload,dict):raise ValueError('Run-memory configuration must be an object')
    if (payload.get("mode") or "off") == "off":
        return None

    from kernel_memory.features import extract_task_features

    payload = dict(payload)
    payload["phase"] = "optimization"
    payload["run_id"] = args.run_id
    payload["task_id"] = args.task_id
    payload["task_name"] = args.task_name
    payload["task_features"] = payload.get("task_features") or extract_task_features(args.problem.resolve())
    payload["compatibility"] = _detect_environment(args.model, args.gpu_arch)
    payload["evidence_dir"] = str(args.log_dir)
    return payload


def _pairing_payload(args):
    if args.pair_config is None:
        return None
    from .config import RunnerConfig
    from .optimization_pairing import payload
    config = RunnerConfig.from_json(args.pair_config)
    config.validate()
    for actual, expected in ((args.model, config.model), (args.rounds, config.optimization_rounds),
        (args.strategy, config.optimization_strategy), (args.top_kernels, config.optimization_top_kernels),
        (args.bottlenecks, config.optimization_bottlenecks), (args.max_no_improvement, config.optimization_max_no_improvement),
        (args.gpu_id, config.gpu_id), (args.seed, config.random_seed), (args.gpu_arch, config.gpu_arch)):
        if actual != expected:
            raise ValueError('Paired optimization command/config mismatch')
    import os
    if (os.environ.get('KERNELAGENT_REQUEST_RETRY_POLICY') != config.llm_retry_policy
            or os.environ.get('KERNELAGENT_LLM_POLICY') != 'phase-v2'
            or os.environ.get('KERNELAGENT_FAIR_COMPARISON') != '1'):
        raise ValueError('Paired optimization environment does not match declared transport/precision')
    pairing = payload(config, args.task_id)
    if config.common_start_extra_rounds > 1:
        pairing["common_start_extra_rounds"] = config.common_start_extra_rounds
    if config.common_start_feedback_protocol != 'off' and args.common_start:
        pairing['feedback_protocol'] = config.common_start_feedback_protocol
        pairing['feedback_gpu_id'] = config.gpu_id
    if config.common_start_trial_protocol and args.common_start:
        pairing['trial_protocol'] = config.common_start_trial_protocol
    return pairing


def _bound_generation_verification(args, initial_kernel, test_source):
    """Bind a passed same-task verification to the optimizer's exact inputs."""
    path = args.verified_initial_generation
    if path is None:
        return None
    kernel_sha = hashlib.sha256(initial_kernel.encode()).hexdigest()
    test_sha = hashlib.sha256(test_source.encode()).hexdigest()
    try:
        raw = path.read_bytes()
        result = json.loads(raw)
        inputs = json.loads(path.with_name('inputs.json').read_bytes())
        config = inputs['config']
        selected_index = result['selected_index']
        if type(selected_index) is not int or selected_index < 0:
            return None
        slot = result['slots'][selected_index]
        selected = slot['candidate_index']
        passes_path = path.parent / f'slot_{selected}' / 'verification' / 'verification_passes.json'
        passes_raw = passes_path.read_bytes()
        if (result['protocol'] != 'timed-all-v1' or result['status'] != 'completed'
                or result['success'] is not True or slot['status'] != 'passed'
                or selected != selected_index
                or slot['verification']['success'] is not True
                or slot['verification']['source'] != initial_kernel
                or slot['verification']['verification_test_sha256'] != test_sha
                or slot['measurement']['qualified'] is not True
                or inputs['problem_sha256'] != hashlib.sha256(args.problem.read_bytes()).hexdigest()
                or inputs['test_code'] != test_source or config['random_seed'] != args.seed
                or config['gpu_id'] != args.gpu_id
                or not any(isinstance(p, dict) and p.get('status') == 'returned' and p.get('success') is True
                           and p.get('candidate_sha256') == kernel_sha for p in json.loads(passes_raw))):
            return None
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return None
    return {'source': str(path.resolve()), 'result_sha256': hashlib.sha256(raw).hexdigest(),
            'verification_sha256': hashlib.sha256(passes_raw).hexdigest(),
            'kernel_sha256': kernel_sha, 'test_sha256': test_sha, 'candidate_index': selected}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True, type=Path)
    parser.add_argument("--kernel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata-output", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--strategy", default="greedy", choices=["greedy", "beam_search"]
    )
    parser.add_argument("--rounds", required=True, type=int)
    parser.add_argument("--top-kernels", required=True, type=int)
    parser.add_argument("--bottlenecks", required=True, type=int)
    parser.add_argument("--max-no-improvement", required=True, type=int)
    parser.add_argument("--gpu-id", required=True, type=int)
    parser.add_argument("--gpu-arch", action="append", default=[])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        "--memory-config",
        type=Path,
        default=None,
        help="Optional JSON memory configuration (mode/store_dir/limits)",
    )
    parser.add_argument("--run-id", default="unknown")
    parser.add_argument("--task-id", type=int, default=-1)
    parser.add_argument("--task-name", default="task")
    parser.add_argument('--pair-config', type=Path, default=None)
    parser.add_argument('--verified-initial-generation', type=Path)
    shared = parser.add_mutually_exclusive_group()
    shared.add_argument('--prepare-common-start', type=Path)
    shared.add_argument('--common-start', type=Path)
    args = parser.parse_args()

    metadata: dict[str, Any] = {
        "success": False,
        "strategy": args.strategy,
        "rounds_requested": args.rounds,
        "optimized": False,
    }

    try:
        pairing_config = _pairing_payload(args)
        initial_kernel = args.kernel.read_text(encoding="utf-8")
        from .fairness import enabled, check_candidate_file, PRECISION_POLICY
        if enabled():
            check_candidate_file(args.kernel)
            metadata['precision_policy'] = PRECISION_POLICY
        args.log_dir.mkdir(parents=True, exist_ok=True)
        from utils.timeout_contract import runtime as runtime_timeouts
        metadata['effective_timeouts']=runtime_timeouts()
        (args.log_dir/'effective_timeouts.json').write_text(json.dumps(metadata['effective_timeouts'],indent=2)+'\n')
        test_source = build_test_source(args.problem.read_text(), seed=args.seed) if enabled() else build_test_source()
        (args.log_dir / "test.py").write_text(test_source, encoding="utf-8")
        initial_verification = _bound_generation_verification(args, initial_kernel, test_source) if enabled() else None
        if initial_verification is not None:
            metadata['same_task_initial_verification'] = initial_verification

        from triton_kernel_agent.opt_manager import OptimizationManager

        gpu_name = _detect_gpu_name()
        common_start = {}
        ordinary_history = []
        binding = None
        if args.prepare_common_start or args.common_start:
            rounds = 1 if args.prepare_common_start else (pairing_config or {}).get("common_start_extra_rounds", 1)
            if not enabled() or args.strategy != "greedy" or args.rounds != rounds or not gpu_name:
                raise ValueError("Shared optimizer start does not match the declared greedy search budget")
            binding = {
                "protocol": "common-optimizer-start-v1", "kernel_sha256": hashlib.sha256(initial_kernel.encode()).hexdigest(),
                "problem_sha256": hashlib.sha256(args.problem.read_bytes()).hexdigest(),
                "test_sha256": hashlib.sha256(test_source.encode()).hexdigest(),
                "seed": args.seed, "gpu_name": gpu_name, "model": args.model,
            }
            if args.prepare_common_start:
                if args.memory_config is not None:
                    raise ValueError("The common optimizer diagnosis must be prepared with empty memory")
                common_start["prepare_initial_state"] = True
            else:
                raw = args.common_start.read_bytes()
                saved = json.loads(raw)
                state = saved["initial_state"]
                latency = state["initial_kernel_ms"]
                if (saved["binding"] != binding or type(latency) not in (int, float)
                        or not math.isfinite(latency) or latency <= 0
                        or not (state["profile"] or {}).get("ncu_metrics")):
                    raise ValueError("The optimizer's common start does not match this task, source and test")
                ordinary_history = saved.get("ordinary_optimization_attempts", [])
                if not isinstance(ordinary_history, list) or len(ordinary_history) > 5:
                    raise ValueError("Invalid same-task ordinary optimizer history")
                common_start["prepared_initial_state"] = state
                metadata["common_start_sha256"] = hashlib.sha256(raw).hexdigest()
                if pairing_config and pairing_config.get('feedback_protocol'):
                    pairing_config['feedback_start_sha256'] = metadata['common_start_sha256']
                    metadata['feedback_protocol'] = pairing_config['feedback_protocol']
        if args.strategy == "beam_search":
            strategy_config: dict[str, Any] = {
                "num_top_kernels": args.top_kernels,
                "num_bottlenecks": args.bottlenecks,
                "num_expanding_parents": args.top_kernels,
                "samples_per_prompt": 1,
            }
            num_workers = args.top_kernels * args.bottlenecks
        else:
            strategy_config = {"max_no_improvement": args.max_no_improvement}
            num_workers = 1

        memory_config = _build_memory_config(args)

        manager = OptimizationManager(
            strategy=args.strategy,
            num_workers=num_workers,
            max_rounds=args.rounds,
            log_dir=args.log_dir,
            database_path=args.log_dir / "program_database.json",
            strategy_config=strategy_config,
            openai_model=args.model,
            high_reasoning_effort=False,
            gpu_ids=[args.gpu_id],
            gpu_name=gpu_name,
            target_platform="cuda",
            memory_config=memory_config,
            **({'pairing_config': pairing_config} if pairing_config else {}),
        )
        manager.shared_history.extend(ordinary_history)
        result = manager.run_optimization(
            initial_kernel=initial_kernel,
            problem_file=args.problem.resolve(),
            test_code=test_source,
            max_rounds=args.rounds,
            **({'initial_verification_reused': True} if initial_verification is not None else {}),
            **common_start,
        )
        if args.prepare_common_start and result.get("success"):
            from .resume_prefix import _atomic_json
            _atomic_json(args.prepare_common_start, _json_safe({
                "binding": binding, "initial_state": result.pop("prepared_initial_state"),
            }))
            metadata["common_start_prepared"] = True
        metadata.update(_json_safe(result))
        best_kernel = result.get("kernel_code")
        metadata.update(optimization_effect(
            initial_kernel, best_kernel, result.get('initial_kernel_time_ms'), result.get('best_time_ms')))
        metadata['optimization_stage_completed'] = bool(result.get('success') and best_kernel)
        if result.get("success") and best_kernel:
            args.output.write_text(best_kernel, encoding="utf-8")
            metadata["optimized"] = True
            metadata["output"] = str(args.output.resolve())
    except BaseException as exc:  # keep the pipeline alive on optimizer errors
        metadata = {
            "success": False,
            "strategy": args.strategy,
            "rounds_requested": args.rounds,
            "optimized": False,
            "error": str(exc),
            "exception": exc.__class__.__name__,
        }
        try:
            from .optimization_process import control
            bounded = control()
            if bounded:
                bounded.hold(str(exc))
        except Exception as control_error:
            metadata['control_error'] = str(control_error)

    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_output.write_text(
        json.dumps(_json_safe(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0 if metadata.get("optimized") or metadata.get("common_start_prepared") else 1


if __name__ == "__main__":
    raise SystemExit(main())
