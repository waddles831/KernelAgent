"""Run one KernelAgent generation task in an isolated child process."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
import math
from pathlib import Path
from typing import Any


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _build_generation_memory(args, *, compatibility=None) -> tuple[Any, str | None]:
    """Build a read-only memory bridge and retrieve seed-generation context.

    Returns ``(bridge_or_None, context_or_None)``.  Retrieval happens before any
    seed exists, so only source-derived task features are known and the
    bottleneck is explicitly ``unknown`` (never a profiled parent).
    """
    if not args.memory_config:
        return None, None
    path = Path(args.memory_config)
    if not path.exists():
        raise ValueError('Requested run-memory configuration does not exist')
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('Invalid requested run-memory configuration') from exc
    if not isinstance(payload,dict):raise ValueError('Run-memory configuration must be an object')
    if (payload.get("mode") or "off") == "off":
        return None, None

    from kernel_memory.features import extract_task_features
    from kernel_memory.integration import MemoryBridge, detect_environment

    payload = dict(payload)
    payload["run_id"] = args.run_id
    payload["task_id"] = args.task_id
    payload["task_name"] = args.task_name
    payload["task_features"] = payload.get("task_features") or extract_task_features(args.problem.resolve())
    payload["compatibility"] = compatibility if compatibility is not None else detect_environment(model=args.model)
    payload["phase"] = "generation"

    bridge = MemoryBridge(payload)
    if not bridge.enabled:
        return bridge, None
    context = bridge.build_context(
        bottleneck_category="unknown",
        bottleneck_summary="seed generation (no profile available)",
        round_num=0,
        worker_id=None,
    )
    return bridge, (context or None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--candidate-count", required=True, type=int)
    parser.add_argument("--cpu-worker-limit", required=True, type=int)
    parser.add_argument("--search-budget", required=True, type=int)
    parser.add_argument("--llm-timeout-s", required=True, type=int)
    parser.add_argument("--test-timeout-s", required=True, type=int)
    parser.add_argument("--kernel-output", required=True, type=Path)
    parser.add_argument("--metadata-output", required=True, type=Path)
    parser.add_argument(
        "--memory-config",
        type=Path,
        default=None,
        help="Optional JSON memory configuration for seed-generation retrieval",
    )
    parser.add_argument("--memory-retrievals-output", type=Path, default=None)
    parser.add_argument("--run-id", default="unknown")
    parser.add_argument("--task-id", type=int, default=-1)
    parser.add_argument("--task-name", default="task")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--timed-generation-config', type=Path, default=None)
    parser.add_argument(
        "--no-project-contract",
        action="store_true",
        help="Disable the project-evaluator correctness contract test",
    )
    args = parser.parse_args()

    if args.timed_generation_config is not None:
        # Reserve before retrieval (which can itself make a paid selector call).
        # A duplicate must not overwrite the original metadata with an error.
        args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
        if (args.metadata_output.exists() or args.kernel_output.exists()
                or (args.metadata_output.parent / 'timed_generation').exists()):
            raise FileExistsError('Timed generation output already exists; no duplicate/resume')
        with (args.metadata_output.parent / 'timed_generation_launch.json').open('x') as handle:
            json.dump({'protocol': 'timed-all-v1', 'status': 'reserved',
                       'config': str(args.timed_generation_config.resolve())}, handle)

    metadata: dict[str, Any] = {"success": False, "route": None, "details": {}}
    bridge = None
    try:
        if args.timed_generation_config is not None:
            # Validate before any retrieval/model action, and bypass the router
            # entirely so neither Fuser nor fallback can change this protocol.
            from kernelbench_runner.config import RunnerConfig
            from kernelbench_runner.timed_generation import run
            config = RunnerConfig.from_json(args.timed_generation_config)
            config.validate()
            for argument, configured in ((args.candidate_count, config.candidate_count),
                                         (args.search_budget, config.search_budget),
                                         (args.model, config.model), (args.seed, config.random_seed),
                                         (args.test_timeout_s, config.agent_test_timeout_s),
                                         (args.cpu_worker_limit, config.cpu_worker_limit),
                                         (args.llm_timeout_s, config.llm_timeout_s)):
                if argument != configured:
                    raise ValueError('Timed generation command/config mismatch')
            if args.no_project_contract:
                raise ValueError('Timed generation cannot disable the project contract')
            if config.generation_control_path and config.memory_mode == 'continual':
                from .generation_environment import isolated_environment
                compatibility = isolated_environment(args, config)
                bridge, retrieval_context = _build_generation_memory(args, compatibility=compatibility)
            else:
                bridge, retrieval_context = _build_generation_memory(args)
            metadata = run(args, config, bridge, retrieval_context)
            code = metadata.pop('kernel_code')
            if code is not None:
                args.kernel_output.parent.mkdir(parents=True, exist_ok=True)
                args.kernel_output.write_text(code)
                metadata['kernel_output'] = str(args.kernel_output.resolve())
            return _finish(args, metadata, bridge)
        # Retrieve before constructing the router so the context reaches both
        # the direct KernelAgent and Fuser routes.
        bridge, retrieval_context = _build_generation_memory(args)

        # Verify candidates against the project evaluator's contract instead of
        # a self-generated test (float32, allclose 1e-3, output dtype match).
        contract_test = None
        contract_verifier = None
        if not args.no_project_contract:
            from kernelbench_runner.project_test import (
                build_kernelagent_test_from_path,
                run_contract_test,
            )

            contract_test = build_kernelagent_test_from_path(
                args.problem.resolve(), seed=args.seed
            )

            def contract_verifier(kernel_code: str):
                return run_contract_test(
                    kernel_code, contract_test, timeout_s=args.test_timeout_s
                )

        # Import after the parent process has selected CUDA_VISIBLE_DEVICES.
        from Fuser.auto_agent import AutoKernelRouter

        router = AutoKernelRouter(
            ka_model=args.model,
            ka_num_workers=args.candidate_count,
            ka_max_rounds=args.search_budget,
            router_model=args.model,
            extract_model=args.model,
            dispatch_model=args.model,
            compose_model=args.model,
            workers=args.cpu_worker_limit,
            max_iters=args.search_budget,
            compose_max_iters=args.search_budget,
            llm_timeout_s=args.llm_timeout_s,
            run_timeout_s=args.test_timeout_s,
            test_timeout_s=args.test_timeout_s,
            dispatch_jobs=1,
            verify=True,
            allow_fallback=True,
            target_platform="cuda",
            ignore_router_config=True,
            use_router_cache=False,
            retrieval_context=retrieval_context,
            contract_verifier=contract_verifier,
        )
        result = router.solve(args.problem.resolve(), test_code=contract_test)
        metadata = {
            "success": bool(result.success),
            "route": result.route,
            "details": _json_safe(result.details),
            "worker_id": getattr(result, "worker_id", None),
            "project_contract_test_provided": contract_test is not None,
            "project_contract_test_used": (
                contract_test is not None
                and result.route in ("kernelagent", "fuser")
            ),
        }
        details = result.details if isinstance(result.details, dict) else {}
        session_dir = details.get("session_dir")
        if session_dir:
            seed_files = list(Path(session_dir).glob("seed_*.py"))
            metadata["candidate_count"] = len(seed_files) if seed_files else None
        else:
            metadata["candidate_count"] = None
        metadata["iterations"] = details.get("rounds")
        if metadata["iterations"] is None:
            composition = details.get("composition")
            if isinstance(composition, dict):
                metadata["iterations"] = composition.get("rounds")
        if bridge is not None and bridge.enabled and bridge.config.protocol=='quality-v5':
            from kernel_memory.adoption import report
            delivery=bridge.retrieval_records[-1] if bridge.retrieval_records else None
            metadata['memory_decision']=report(result.kernel_code or '',delivery,candidate_available=bool(result.kernel_code))
        if result.kernel_code:
            import os
            if os.environ.get('KERNELAGENT_FAIR_COMPARISON') == '1':
                from .fairness import validate_fp32_source, PRECISION_POLICY
                validate_fp32_source(result.kernel_code)
                metadata['fairness'] = {'candidate_selection': 'lowest_passing_index',
                                        'precision': PRECISION_POLICY,
                                        'cache_dir': os.environ.get('KERNELAGENT_RESPONSE_CACHE_DIR')}
            args.kernel_output.parent.mkdir(parents=True, exist_ok=True)
            args.kernel_output.write_text(result.kernel_code, encoding="utf-8")
            metadata["kernel_output"] = str(args.kernel_output.resolve())
        else:
            metadata["error"] = details.get("error") or "KernelAgent returned no kernel source"
            metadata["infrastructure_error"] = bool(details.get("infrastructure_error"))
    except BaseException as exc:
        metadata = {
            "success": False,
            "route": None,
            "error": str(exc),
            "exception": exc.__class__.__name__,
        }
        if args.timed_generation_config is not None:
            metadata['infrastructure_error'] = True
            metadata['route'] = 'kernelagent_timed_all'

    return _finish(args, metadata, bridge)


def _finish(args, metadata, bridge):
    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    if bridge is not None:
        metadata["memory"] = _json_safe(bridge.summary())
        if args.memory_retrievals_output is not None:
            args.memory_retrievals_output.parent.mkdir(parents=True, exist_ok=True)
            with args.memory_retrievals_output.open("w", encoding="utf-8") as handle:
                for record in bridge.retrieval_records:
                    handle.write(json.dumps(_json_safe(record)) + "\n")
    args.metadata_output.write_text(
        json.dumps(_json_safe(metadata), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0 if metadata.get("success") and metadata.get("kernel_output") else 1


if __name__ == "__main__":
    raise SystemExit(main())
