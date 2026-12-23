"""Sequential KernelAgent → KernelBench-task benchmark runner."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import signal
import hashlib
import shutil
import subprocess
import sys
import time
from typing import Any

from .adapter import wrap_kernel_as_modelnew
from .config import COMMON_START_OPTIMIZER_ADOPTION, PROTECTED_OPTIMIZER_ADOPTION, REPO_ROOT, RunnerConfig
from .schema import TaskResult


def _resolve_starting_kernel(
    config: RunnerConfig, task_id: int, task_path: Path
) -> str | None:
    """Locate a reusable starting kernel for a task, or ``None``.

    Looks under ``config.starting_kernel_root`` for the task's artifact key
    (``<NNN_task>/kernel_function.py``), matching a prior seed run's layout.
    Returns a string path (JSON-serializable) or ``None``.
    """
    if not config.starting_kernel_root:
        return None
    root = Path(config.starting_kernel_root).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    task_key = f"{task_id:03d}_{task_path.stem}"
    for candidate in (
        root / task_key / "kernel_function.py",
        root / task_key / "kernel.py",
        root / f"{task_key}.py",
        root / task_path.name,
    ):
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def _memory_enabled_helpers():
    """Import memory helpers lazily so off-mode runs have no import cost."""
    from kernel_memory import integration as memory_integration
    from kernel_memory import collector as memory_collector
    from kernel_memory.features import extract_task_features
    from kernel_memory.store import MemoryStore

    return memory_integration, memory_collector, extract_task_features, MemoryStore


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


def _l1_task_map(kernelbench_root: Path) -> dict[int, Path]:
    level1_dir = kernelbench_root / "KernelBench" / "level1"
    if not level1_dir.is_dir() and kernelbench_root.name == "KernelBench":
        level1_dir = kernelbench_root / "level1"
    if not level1_dir.is_dir():
        raise FileNotFoundError(f"KernelBench L1 directory not found: {level1_dir}")

    task_map: dict[int, Path] = {}
    for path in level1_dir.glob("*.py"):
        match = re.match(r"^(\d+)_", path.name)
        if match:
            task_map[int(match.group(1))] = path.resolve()
    if not task_map:
        raise RuntimeError(f"No numbered L1 task files found in {level1_dir}")
    return task_map


def select_tasks(
    task_map: dict[int, Path], config: RunnerConfig, select_all: bool
) -> list[Path]:
    available_ids = sorted(task_map)
    if select_all:
        selected_ids = available_ids
    elif config.task_ids is not None:
        selected_ids = list(config.task_ids) if config.memory_folds else sorted(config.task_ids)
    elif config.task_range is not None:
        start, end = config.task_range
        selected_ids = [task_id for task_id in available_ids if start <= task_id <= end]
    else:
        raise ValueError("Select tasks with --task-id, --task-range, or --all")

    missing = [task_id for task_id in selected_ids if task_id not in task_map]
    if missing:
        raise ValueError(f"KernelBench L1 task IDs not found: {missing}")
    if not selected_ids:
        raise ValueError("Task selection is empty")
    return [task_map[task_id] for task_id in selected_ids]


def _prepare_environment(config: RunnerConfig) -> dict[str, str]:
    if not os.environ.get(config.api_key_env):
        try:
            from dotenv import load_dotenv

            load_dotenv(REPO_ROOT / ".env")
        except ImportError:
            pass
    env = os.environ.copy()
    if config.transport_error_hold_file:
        env['KERNELAGENT_TRANSPORT_HOLD_FILE'] = config.transport_error_hold_file
    for key in ('KERNELAGENT_RUN_DIR','KERNELAGENT_MEMORY_NAMESPACE_ID'):env.pop(key,None)
    secret = env.get(config.api_key_env)
    if not secret:
        raise ValueError(
            f"Set the API key in environment variable {config.api_key_env}; "
            "the runner does not read or store API key values from config files"
        )

    # KernelAgent's current OpenAI provider reads OPENAI_API_KEY. Copy the value
    # within the child process environment only; never serialize or print it.
    env["OPENAI_API_KEY"] = secret
    if config.api_base_url:
        env["OPENAI_BASE_URL"] = config.api_base_url
    env["OPENAI_MODEL"] = config.model
    env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_id)
    env['KERNELAGENT_EVALUATION_PROTOCOL'] = config.evaluation_protocol
    env['KERNELAGENT_INVOCATION_PROTOCOL'] = config.invocation_protocol
    env['KERNELAGENT_PROFILE_PROTOCOL'] = 'launch-attribution-v1' if config.memory_protocol=='quality-v5' else 'legacy'
    from utils.timeout_contract import ENV_KEYS,environment,effective
    for key in ENV_KEYS:env.pop(key,None)
    env.update(environment(config))
    env['KERNELAGENT_REQUEST_RETRY_POLICY'] = effective(config)['llm_retry_policy']
    env['KERNELAGENT_NUM_CORRECT_TRIALS'] = str(config.num_correct_trials)
    env['KERNELAGENT_BENCHMARK_CACHE_POLICY'] = config.benchmark_cache_policy
    env['KERNELAGENT_BENCHMARK_WARMUP_MS'] = str(config.benchmark_warmup_ms)
    env['KERNELAGENT_BENCHMARK_REP_MS'] = str(config.benchmark_rep_ms)
    env['KERNELAGENT_MEMORY_PROTOCOL'] = config.memory_protocol if config.memory_mode != 'off' else 'v1'
    from .generation_control import PATH_ENV, SHA_ENV
    for key in (PATH_ENV, SHA_ENV):
        env.pop(key, None)
    if config.generation_control_path:
        env[PATH_ENV] = str(Path(config.generation_control_path).resolve())
        env[SHA_ENV] = config.generation_control_sha256
    # Explicit config gates keep running legacy batches on their old protocol.
    for key in ('KERNELAGENT_FAIR_COMPARISON', 'KERNELAGENT_RESPONSE_CACHE_DIR',
                'KERNELAGENT_RESPONSE_CACHE_EVENTS', 'KERNELAGENT_TEST_TIMEOUT_S', 'KERNELAGENT_LLM_TIMEOUT_S',
                'KERNELAGENT_LLM_POLICY', 'KERNELAGENT_LLM_EVENTS'):
        env.pop(key, None)
    if config.fair_comparison:
        env['KERNELAGENT_FAIR_COMPARISON'] = '1'
        env['KERNELAGENT_LLM_POLICY'] = config.llm_policy
        env['KERNELAGENT_LLM_EVENTS'] = str(
            config.resolved_output_root() / config.experiment_name / 'llm_request_events.jsonl')
        env['KERNELAGENT_RESPONSE_CACHE_DIR'] = str(Path(config.response_cache_dir).resolve())
        env['KERNELAGENT_RESPONSE_CACHE_EVENTS'] = str(
            config.resolved_output_root() / config.experiment_name / 'llm_response_cache_events.jsonl')
        env['TRITON_F32_DEFAULT'] = 'ieee'
        env['KERNELAGENT_TEST_TIMEOUT_S'] = str(config.agent_test_timeout_s)
        env['KERNELAGENT_LLM_TIMEOUT_S'] = str(config.llm_timeout_s)
    # Reduce allocator fragmentation on memory-heavy L1 tasks (e.g. the
    # 4096x393216 elementwise problems).  Applied to generation, optimization
    # and evaluation children uniformly so both A/B arms see the same setting.
    # PyTorch >= 2.9 renamed the variable; set the new name to avoid the
    # deprecation warning and fall back for older Torch only if unset.
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    if config.compiler_cache_protocol == 'private-arm-v1':
        root = config.resolved_output_root() / config.experiment_name / 'compiler_cache'
        for key, name in (('TRITON_CACHE_DIR', 'triton'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor'),
                          ('CUDA_CACHE_PATH', 'cuda'), ('PYTORCH_KERNEL_CACHE_PATH', 'torch_kernels')):
            env[key] = str(root / name)
        env.pop('TRITON_CACHE_MANAGER', None)
        env['TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE'] = '0'
        env['TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE'] = '0'
    python_path = [str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    return env


def _cleanup_process_group(pid: int) -> None:
    """Terminate any grandchildren left in a finished child's process group.

    Generation and optimization children spawn worker subprocesses that touch
    the GPU.  Letting those linger into the next pipeline stage causes CUDA OOM
    in evaluation, so once the direct child exits we reap its whole group.
    """
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(0.5)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _run_child(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    timeout_s: int,
) -> tuple[int | None, bool]:
    """Run an isolated task process and kill its process group on timeout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    from .generation_control import PATH_ENV, SHA_ENV, Control, OPTIMIZATION_VERSION
    if env.get(PATH_ENV):
        bounded = Control(env[PATH_ENV], env[SHA_ENV])
        if bounded.policy['protocol'] == OPTIMIZATION_VERSION:
            from utils.owned_subprocess import run
            try:
                result = run(command, cwd=cwd, env=env, report_path=log_path.with_suffix('.owned.json'),
                             log_path=log_path, timeout=timeout_s)
                return result.returncode, False
            except subprocess.TimeoutExpired:
                bounded.hold('Outer task child timed out after owned cleanup')
                return None, True
            except BaseException as exc:
                bounded.hold(str(exc))
                raise
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            return None, True
        # Reap orphaned workers before returning to the caller.
        _cleanup_process_group(process.pid)
        return code, False


def _run_final_evaluation(command, *, config, env, output, log_path, task_id, admission_wait):
    """Retry only the same evaluator after confirmed competing GPU occupancy."""
    from .campaign_budget import check_task_boundary, gpu_contention_after_oom

    eligible = (admission_wait is not None and config.campaign_stop_file
                and not config.generation_control_path)
    def execute():
        return _run_child(command, cwd=REPO_ROOT, env=env,
                          log_path=log_path, timeout_s=config.evaluation_timeout_s)
    if not eligible:
        return execute()

    run_dir = config.resolved_output_root() / config.experiment_name
    inputs = [Path(command[command.index(flag) + 1]) for flag in ('--problem', '--modelnew')]
    fingerprints = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    check_task_boundary(config.campaign_stop_file, run_dir, task_id,
                        gpu_id=config.gpu_id, admission_wait=admission_wait)
    attempt = 0
    while True:
        code, timed_out = execute()
        evaluation = _read_json(output)
        if timed_out or not evaluation.get('oom'):
            return code, timed_out
        trials = (evaluation.get('metadata') or {}).get('correctness_trials') or {}
        errors = [evaluation.get('error'), evaluation.get('fatal_error')]
        errors.extend(trial.get('error') for trial in trials.get('results', []))
        contention = gpu_contention_after_oom(
            config.gpu_id, '\n'.join(str(error) for error in errors if error))
        if contention is None:
            return code, timed_out
        attempt += 1
        archived = log_path.parent / f'{log_path.stem}_external_oom_{attempt:02d}'
        archived.mkdir()
        output.rename(archived / output.name)
        log_path.rename(archived / log_path.name)
        from .resume_prefix import _atomic_json
        _atomic_json(archived / 'retry.json', {
            'task_id': task_id, 'attempt': attempt, 'bound_inputs': fingerprints,
            'failed_evaluation_sha256': hashlib.sha256((archived / output.name).read_bytes()).hexdigest(),
            **contention,
        })
        check_task_boundary(config.campaign_stop_file, run_dir, task_id,
                            gpu_id=config.gpu_id, admission_wait=admission_wait)
        if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
               for path, expected in fingerprints.items()):
            raise RuntimeError('Final evaluation inputs changed while waiting to retry GPU OOM')


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _generation_session_dirs(agent_metadata: dict[str, Any] | None) -> list[Path]:
    """Locate KernelAgent generation sessions for either route.

    Direct route: ``details.session_dir``.
    Fuser route: each subgraph in ``details.kernels_summary`` has its own
    ``session_dir``.  Duplicates are removed while preserving order.
    """
    details = (agent_metadata or {}).get("details") or {}
    candidates: list[str] = []
    direct = details.get("session_dir")
    if direct:
        candidates.append(str(direct))

    summary_path = details.get("kernels_summary")
    if summary_path and Path(summary_path).is_file():
        try:
            items = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            items = None
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("session_dir"):
                    candidates.append(str(item["session_dir"]))

    seen: set[str] = set()
    result: list[Path] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            result.append(Path(candidate))
    return result


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _agent_iterations(metadata: dict[str, Any]) -> int | None:
    reported = metadata.get("iterations")
    if reported is not None:
        try:
            return int(reported)
        except (TypeError, ValueError):
            pass
    details = metadata.get("details")
    if not isinstance(details, dict):
        return None
    rounds = details.get("rounds")
    if rounds is None:
        composition = details.get("composition")
        if isinstance(composition, dict):
            rounds = composition.get("rounds")
    try:
        return int(rounds) if rounds is not None else None
    except (TypeError, ValueError):
        return None


def _agent_candidate_count(metadata: dict[str, Any]) -> int | None:
    reported = metadata.get("candidate_count")
    if reported is not None:
        try:
            return int(reported)
        except (TypeError, ValueError):
            pass
    details = metadata.get("details")
    if not isinstance(details, dict):
        return None
    session_dir = details.get("session_dir")
    if session_dir:
        seeds = list(Path(session_dir).glob("seed_*.py"))
        return len(seeds) if seeds else None
    return None


def optimization_stage_status(requested, agent_success, metadata, timed_out=False):
    metadata = metadata or {}
    if not requested:
        status = 'not_requested'
    elif not agent_success:
        status = 'generation_unavailable'
    elif timed_out:
        status = 'timed_out'
    elif metadata.get('success') and metadata.get('optimized'):
        status = 'completed'
    else:
        status = 'failed'
    return {'requested': requested, 'status': status,
            'valid_for_effect_comparison': status in ('not_requested', 'completed')}


def _result_status(
    agent_success: bool,
    evaluation: dict[str, Any] | None,
    generation_timeout: bool,
    evaluation_timeout: bool,
    adapter_error: str | None,
) -> str:
    if generation_timeout:
        return "generation_timeout"
    if not agent_success:
        return "generation_failed"
    if adapter_error:
        return "adapter_failed"
    if evaluation_timeout:
        return "evaluation_timeout"
    if not evaluation:
        return "evaluation_failed"
    if evaluation.get("fatal_error"):
        return "evaluation_failed"
    if not evaluation.get("compiled"):
        return "compile_failed"
    if not evaluation.get("runtime_success"):
        return "runtime_failed"
    if evaluation.get("oom"):
        return "oom"
    if not evaluation.get("correct"):
        return "incorrect"
    if _positive_float(evaluation.get("candidate_latency_ms")) is None:
        return "timing_failed"
    return "passed"


def _compat_from_evaluation(
    evaluation: dict[str, Any] | None,
    config: RunnerConfig,
    *,
    build_compatibility,
) -> dict[str, Any]:
    """Compatibility fingerprint from evaluator metadata, else best-effort."""
    meta = (evaluation or {}).get("metadata") or {}
    return build_compatibility(
        gpu_name=meta.get("gpu"),
        torch_version=meta.get("torch_version"),
        triton_version=meta.get("triton_version"),
        cuda_version=None,
        gpu_arch=config.gpu_arch,
        model=config.model,
    )


def _child_memory_payload(memory_config) -> dict[str, Any]:
    return {
        "mode": memory_config.normalized_mode(),
        "protocol": memory_config.protocol,
        "distillation_protocol": memory_config.extra.get('distillation_protocol', 'off'),
        "hypothesis_delivery": memory_config.extra.get('hypothesis_delivery', True),
        "hypothesis_control": memory_config.extra.get('hypothesis_control', 'linked'),
        "semantic_selection_protocol": memory_config.extra.get('semantic_selection_protocol', 'off'),
        "semantic_pool_protocol": memory_config.extra.get('semantic_pool_protocol', 'score-prefix-v1'),
        "proposal_evidence_protocol": memory_config.extra.get("proposal_evidence_protocol", "off"),
        "source_context_protocol": memory_config.extra.get('source_context_protocol', 'off'),
        "source_candidate_protocol": memory_config.extra.get('source_candidate_protocol', 'off'),
        "semantic_model": memory_config.extra.get('model'),
        "semantic_api_base_url": memory_config.extra.get('api_base_url'),
        "semantic_api_key_env": memory_config.extra.get('api_key_env'),
        "semantic_request_retry_policy": memory_config.extra.get('request_retry_policy', 'per-attempt-v1'),
        "namespace_id":memory_config.namespace_id,
        "retrieval_policy":memory_config.retrieval_policy, "retrieval_seed":memory_config.retrieval_seed,
        "store_dir": str(memory_config.retrieval_dir()),
        "snapshot_dir": (
            str(memory_config.resolved_snapshot_dir())
            if memory_config.is_frozen()
            else None
        ),
        "snapshot_label": memory_config.snapshot_label,
        "max_items": memory_config.max_items,
        "prompt_budget_chars": memory_config.prompt_budget_chars,
        "include_failures": memory_config.include_failures,
        "allow_foreign_compat": memory_config.allow_foreign_compat,
    }


def _ingest_task_memory(
    *,
    memory_config,
    run_id: str,
    task_id: int,
    task_name: str,
    task_path: Path,
    result_dict: dict[str, Any],
    agent_metadata: dict[str, Any] | None,
    optimization_metadata: dict[str, Any] | None,
    compatibility: dict[str, Any],
    write_store,
    generation_retrievals_path: Path | None = None,
    rule_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize and persist this task's memory evidence.

    Returns a small info dict for the task result metadata.  This is the only
    place the persistent store is appended on the task path.
    """
    _, collector, extract_task_features, _ = _memory_enabled_helpers()
    task_features = extract_task_features(task_path)
    if memory_config.protocol in ("quality-v2", "quality-v3", "quality-v4", "quality-v5"):
        task_features = json.loads(Path(result_dict["artifacts"]["memory_config"]).read_text())["task_features"]

    evidence_dir = (
        (optimization_metadata or {}).get("memory", {}).get("evidence_dir")
        if optimization_metadata
        else None
    )
    protected = result_dict.get("metadata", {}).get("protected_continuation") or {}
    evidence_dirs = [Path(path) for path in (evidence_dir, protected.get("evidence_dir")) if path]
    retrieval_records = [row for directory in evidence_dirs
                         for row in collector.read_jsonl(directory / "optimization_retrievals.jsonl")]
    generation_retrieval_count = 0
    if generation_retrievals_path is not None and Path(
        generation_retrievals_path
    ).exists():
        generation_retrievals = collector.read_jsonl(generation_retrievals_path)
        generation_retrieval_count = len(generation_retrievals)
        retrieval_records.extend(generation_retrievals)

    memory_versions = sorted(
        {
            record.get("memory_version")
            for record in retrieval_records
            if record.get("memory_version")
        }
    )
    memory_version_used = memory_versions[0] if memory_versions else None

    attempt_records: list[dict[str, Any]] = []
    raw_evidence = [row for directory in evidence_dirs
                    for row in collector.read_jsonl(directory / "optimization_attempts.jsonl")]
    if raw_evidence:
        attempt_records.extend(
            collector.attempt_records_from_optimization_evidence(
                raw_evidence,
                run_id=run_id,
                task_id=task_id,
                task_name=task_name,
                task_features=task_features,
                compatibility=compatibility,
                memory_version=memory_version_used,
            )
        )

    generation_count = 0
    if memory_config.record_generation_traces and agent_metadata:
        for session_dir in _generation_session_dirs(agent_metadata):
            generation_records = collector.generation_attempt_records_from_session(
                session_dir,
                run_id=run_id,
                task_id=task_id,
                task_name=task_name,
                task_features=task_features,
                compatibility=compatibility,
                memory_version=memory_version_used,
            )
            generation_count += len(generation_records)
            attempt_records.extend(generation_records)

    task_record = collector.task_result_record_from_result(
        result_dict,
        run_id=run_id,
        task_id=task_id,
        task_name=task_name,
        task_features=task_features,
        compatibility=compatibility,
        memory_version_used=memory_version_used,
        memory_mode_used=memory_config.normalized_mode(),
    )

    if memory_config.protocol in ("quality-v2", "quality-v3", "quality-v4", "quality-v5"):
        from kernel_memory.quality import enrich_records
        task_record, attempt_records = enrich_records(task_record, attempt_records, result_dict,
            raw_evidence)
    write_store.append_task_results([task_record])
    if attempt_records:
        write_store.append_attempts(attempt_records)
    if retrieval_records:
        write_store.append_retrievals(retrieval_records)
    if memory_config.protocol in ("quality-v2", "quality-v3", "quality-v4", "quality-v5"):
        from kernel_memory.quality import consolidate
        consolidate(write_store)

    distillation_info = None
    if memory_config.extra.get('distillation_protocol', 'off') != 'off':
        from kernel_memory.online_distillation import consolidate_task, provider_call
        options = memory_config.extra
        distilled = consolidate_task(write_store, task_id, provider_call(
            model=options['model'], api_key_env=options['api_key_env'],
            base_url=options['api_base_url'],
            events_path=write_store.directory.parent / 'llm_distillation_events.jsonl',
            cache_dir=options.get('response_cache_dir'),
            transport_hold_file=options.get('transport_error_hold_file'),
            retry_policy=options.get('request_retry_policy', 'per-attempt-v1'),
            **({k: options[k] for k in ('control_path', 'control_sha256')} if options.get('control_path') else {}),
            phase='memory_distillation_facts_v1' if options['distillation_protocol']=='mechanism-facts-v1' else 'memory_distillation'),
            protocol=options['distillation_protocol'])
        distillation_info = {'protocol': options['distillation_protocol'],
                             'status': distilled['status'],
                             'input_sha256': distilled['input_sha256'],
                             'hypotheses': len(distilled['hypotheses'])}
    if rule_verification is not None:
        write_store.append_verifications([rule_verification])

    return {
        "mode": memory_config.normalized_mode(),
        "distillation": distillation_info,
        "memory_version_used": memory_version_used,
        "memory_versions_used": memory_versions,
        "attempt_records": len(attempt_records),
        "optimization_attempts": len(attempt_records) - generation_count,
        "generation_attempts": generation_count,
        "generation_retrieval_records": generation_retrieval_count,
        "retrieval_records": len(retrieval_records),
    }


def _blocked_snapshot(store, run_dir, snapshots):
    """Materialize an owned, immutable runtime view of committed folds only."""
    from kernel_memory.ownership import create_owner
    version = store.memory_version()
    if version not in snapshots:
        path = run_dir / 'memory_snapshots' / str(len(snapshots))
        shutil.copytree(store.directory, path,
                        ignore=shutil.ignore_patterns('memory_owner.json'))
        create_owner(path, store.namespace_id, store.owner['origin_experiment_name'],
                     origin_run_dir=run_dir, inherited_from=store.directory)
        files = {}
        for entry in path.rglob('*'):
            if entry.is_symlink():
                raise ValueError('Blocked snapshot contains a symlink')
            if entry.is_file():
                files[str(entry.relative_to(path))] = hashlib.sha256(entry.read_bytes()).hexdigest()
                entry.chmod(0o444)
        binding = {'path': str(path.resolve()), 'memory_version': version,
                   'task_ids': [x['task_id'] for x in store.read_task_results()],
                   'files': files}
        (path.parent / (path.name + '.json')).write_text(json.dumps(binding, indent=2) + '\n')
        snapshots[version] = binding
    return snapshots[version]


def _blocked_ingest(config, task_id, pending, ingest_kwargs):
    """No write-through: stage evidence until the last task of a source fold."""
    if task_id in config.memory_held_out_ids:
        return {'mode': 'continual', 'blocked': True, 'held_out': True,
                'committed': False}
    fold = next(fold for fold in config.memory_folds if task_id in fold)
    pending.append(ingest_kwargs)
    committed = task_id == fold[-1]
    if committed:
        if [item['task_id'] for item in pending] != fold:
            raise ValueError('Incomplete blocked fold cannot be committed')
        for item in pending:
            _ingest_task_memory(**item)
        pending.clear()
    return {'mode': 'continual', 'blocked': True, 'held_out': False,
            'committed': committed, 'fold_task_ids': fold}


def run_experiment(config: RunnerConfig, *, select_all: bool = False) -> Path:
    # One owner at a time, including a second invocation attempting to resume.
    import fcntl
    config.validate()
    config.validate_generation_isolation()
    root = config.resolved_output_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ('.' + config.experiment_name + '.runner.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('This trajectory already has a live runner') from exc
        from .campaign_budget import WAIT_FOR_ASSIGNED_GPU_ENV, gpu_ownership_monitor
        with gpu_ownership_monitor(
            config, wait_for_admission=os.environ.get(WAIT_FOR_ASSIGNED_GPU_ENV) == '1',
        ) as admission_wait:
            return _run_experiment_locked(config, select_all=select_all, admission_wait=admission_wait)


def _run_experiment_locked(
    config: RunnerConfig,
    *,
    select_all: bool = False,
    admission_wait=None,
) -> Path:
    config.validate()
    config.validate_generation_isolation()
    common_start = config.memory_verified_adoption_protocol == COMMON_START_OPTIMIZER_ADOPTION
    protect_optimizer = common_start or config.memory_verified_adoption_protocol == PROTECTED_OPTIMIZER_ADOPTION
    reuse_entries = {}
    if config.common_start_reuse_path:
        from .verified_memory import load_common_start_reuse, validate_common_start_reuse
        reuse_entries = load_common_start_reuse(config)
    frozen_baseline = None
    if config.memory_verified_baseline:
        from .verified_memory import load_frozen_baseline
        frozen_baseline = load_frozen_baseline(config)
    kernelbench_root = config.resolved_kernelbench_root()
    task_map = _l1_task_map(kernelbench_root)
    task_paths = select_tasks(task_map, config, select_all)
    run_id = config.experiment_name
    run_dir = config.resolved_output_root() / config.experiment_name
    restored = None
    if config.resume_in_place:
        from .resume_prefix import restore_blocked_checkpoint, _atomic_json
        restored = restore_blocked_checkpoint(config, run_dir, task_paths)
    env = _prepare_environment(config)
    if restored is None:
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "kernels").mkdir()
        (run_dir / "logs").mkdir()
        (run_dir / 'run_started.json').write_text(json.dumps({
            'time': time.time(), 'pid': os.getpid(), 'run_id': run_id}) + '\n')
    memory_allocation = None
    if config.memory_mode.strip().lower() != 'off':
        if restored is None:
            from kernel_memory.ownership import initialize_run_memory
            memory_allocation = initialize_run_memory(config, run_dir)
        else:
            memory_allocation = _read_json(run_dir / 'config.json').get('memory_allocation')
        env['KERNELAGENT_RUN_DIR'] = str(run_dir.resolve())
        env['KERNELAGENT_MEMORY_NAMESPACE_ID'] = config.memory_namespace_id
    memory_config = config.memory_config()
    write_store = None
    retrieval_store = None
    memory_build_compatibility = None
    if memory_config is not None:
        memory_integration, _, _, MemoryStore = _memory_enabled_helpers()
        memory_build_compatibility = memory_integration.build_compatibility
        if memory_config.write_enabled():
            write_store = MemoryStore(memory_config.write_dir(), read_only=False,namespace_id=memory_config.namespace_id)
        if memory_config.retrieval_enabled():
            retrieval_store = MemoryStore(memory_config.retrieval_dir(), read_only=True,namespace_id=memory_config.namespace_id)
    from utils.protocol_contract import prefix_identity
    if restored is None:
        config_record = config.public_dict()
        config_record['memory_allocation']=memory_allocation
        from utils.timeout_contract import effective
        config_record['effective_timeouts']=effective(config)
        (run_dir/'effective_timeouts.json').write_text(json.dumps(config_record['effective_timeouts'],indent=2)+'\n')
        from utils.protocol_contract import effective as effective_protocols,prefix_identity
        config_record['effective_protocols']=effective_protocols(config)
        (run_dir/'effective_protocols.json').write_text(json.dumps(config_record['effective_protocols'],indent=2)+'\n')
        config_record["selected_task_ids"] = [
            int(path.name.split("_", 1)[0]) for path in task_paths
        ]
        config_record["problem_set"] = "KernelBench L1"
        config_record["problem_set_source"] = "local task definitions only"
        config_record["correctness_evaluator"] = "kernelbench_runner.evaluate_one"
        config_record["performance_benchmark"] = {
            "method": "triton.testing.do_bench",
            "baseline": {
                "name": "torch.compile",
                "mode": "default",
                "dynamic_shapes": False,
                "cuda_graphs": False,
            },
            "warmup_ms": config.benchmark_warmup_ms,
            "rep_ms": config.benchmark_rep_ms,
            "return_mode": "mean",
        }
        config_record["gpu_selection"] = {
            "physical_id": config.gpu_id,
            "visible_device_index": 0,
            "gpu_arch": config.gpu_arch,
        }
        if memory_config is not None:
            memory_public = memory_config.public_dict()
            memory_public["retrieval_memory_version_at_start"] = (
                retrieval_store.memory_version() if retrieval_store is not None else None
            )
            memory_public["frozen_snapshot_version"] = (
                retrieval_store.read_version_info().get("memory_version")
                if memory_config.is_frozen() and retrieval_store is not None
                else None
            )
            config_record["memory"] = memory_public
        else:
            config_record["memory"] = {"mode": "off"}
        (run_dir / "config.json").write_text(
            json.dumps(config_record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    results_path = run_dir / "task_results.jsonl"
    from .resume_prefix import seed_prefix
    inherited_ids = (set(restored['completed_task_ids']) if restored is not None else
        seed_prefix(config.resume_prefix_dir, run_dir,
            [int(path.name.split('_', 1)[0]) for path in task_paths],
            required_protocols=prefix_identity(config) if config.evaluation_protocol=='semantic-v3' else None))
    pending_memory = []
    if restored is not None and restored.get('pending_source_task_ids'):
        pending_ids = set(restored['pending_source_task_ids'])
        problems = {int(path.name.split('_', 1)[0]): path for path in task_paths}
        for record in map(json.loads, results_path.read_text().splitlines()):
            task_id = record['task_id']
            if task_id not in pending_ids:
                continue
            metadata = record['metadata']
            metadata.pop('memory')
            retrievals = record['artifacts'].get('generation_memory_retrievals')
            pending_memory.append(dict(
                memory_config=memory_config, run_id=run_id, task_id=task_id,
                task_name=record['task_name'], task_path=problems[task_id], result_dict=record,
                agent_metadata=metadata['kernelagent'], optimization_metadata=metadata['optimization'],
                compatibility=_compat_from_evaluation(metadata['benchmark'], config,
                                                       build_compatibility=memory_build_compatibility),
                write_store=write_store, generation_retrievals_path=Path(retrievals) if retrievals else None,
            ))
    blocked_snapshots = ({binding['memory_version']: binding for binding in restored['snapshots']}
                         if restored is not None else {})
    continuation_started = False
    replay_path = run_dir / 'interrupted_optimizer.json'
    interrupted_optimizer = _read_json(replay_path) if restored is not None else {}
    for task_path in task_paths:
        task_id = int(task_path.name.split("_", 1)[0])
        if task_id in inherited_ids:
            continue
        from .campaign_budget import check_task_boundary
        check_task_boundary(config.campaign_stop_file, run_dir, task_id,
                            gpu_id=config.gpu_id, admission_wait=admission_wait)
        if restored is not None and not continuation_started:
            _atomic_json(run_dir / 'checkpoint_state.json', {
                'status': 'running', 'continued_after_task_id': restored['completed_task_ids'][-1]})
            with (run_dir / 'continuations.jsonl').open('a') as log:
                log.write(json.dumps({'time': time.time(), 'pid': os.getpid(),
                    'completed_task_ids': restored['completed_task_ids'],
                    'next_task_id': restored['next_task_id'],
                    'original_run_started': restored['run_started'],
                    'cumulative_observed_tokens': restored['cumulative_cost']['observed_usage'].get('total_tokens', 0)}) + '\n')
            continuation_started = True
        task_name = task_path.name
        archived = reuse_entries.get(f'{config.random_seed}:{task_id}')
        archived_paths = validate_common_start_reuse(config, task_path, task_id, archived) if archived else {}
        if config.memory_verified_rules:
            stage = 'H1' if task_id in config.memory_held_out_ids else 'F1'
            if frozen_baseline is not None:
                stage = 'H2' if task_id in config.memory_held_out_ids else 'F2'
            print(f'[{stage}] task {task_id}: starting ordinary exploration', flush=True)
        task_key = f"{task_id:03d}_{task_path.stem}"
        task_artifacts = run_dir / "kernels" / task_key
        task_logs = run_dir / "logs" / task_key
        task_artifacts.mkdir()
        task_logs.mkdir()
        kernel_path = task_artifacts / "kernel_function.py"
        initial_kernel_path = kernel_path
        agent_metadata_path = task_artifacts / "kernelagent_result.json"
        modelnew_path = task_artifacts / "ModelNew.py"
        evaluation_path = task_artifacts / "kernelagent_benchmark_result.json"

        started = time.perf_counter()
        child_memory_path: Path | None = None
        generation_retrievals_path: Path | None = None
        if memory_config is not None:
            child_memory_path = task_artifacts / "memory_config.json"
            child_payload = _child_memory_payload(memory_config)
            if config.memory_verified_rules:
                child_payload['mode'] = 'collect'
            if config.memory_folds:
                binding = _blocked_snapshot(write_store, run_dir, blocked_snapshots)
                if task_id in binding['task_ids'] or set(binding['task_ids']) & set(config.memory_held_out_ids):
                    raise ValueError('Blocked memory includes current/held-out task')
                child_payload['store_dir'] = binding['path']
                child_payload['blocked_snapshot'] = binding
            if memory_config.protocol in ("quality-v2", "quality-v3", "quality-v4", "quality-v5"):
                from kernel_memory.features import extract_task_features
                from kernel_memory.quality import enrich_features
                runtime_path = task_artifacts / "task_runtime.json"
                probe_env = dict(env, CUDA_VISIBLE_DEVICES="")
                from .generation_control import action as controlled_action
                with controlled_action('cpu_probe', runtime_path, config=config):
                    code, timed_out = _run_child([sys.executable, "-m", "kernel_memory.runtime",
                        "--problem", str(task_path), "--output", str(runtime_path),
                        "--seed", str(config.random_seed)], cwd=REPO_ROOT, env=probe_env,
                        log_path=task_logs / "memory_runtime.log", timeout_s=60)
                    if config.generation_control_path and (code != 0 or timed_out):
                        raise RuntimeError('Controlled CPU metadata probe failed')
                if code != 0 or timed_out:
                    raise RuntimeError(f"Memory runtime metadata probe failed on task {task_id}")
                runtime = _read_json(runtime_path)
                child_payload["task_features"] = enrich_features(
                    extract_task_features(task_path), task_path.read_text(), runtime, protocol=memory_config.protocol)
            if config.evaluation_protocol in ('semantic-v2','semantic-v3'):
                child_payload.setdefault('task_features',{})['verification_contract']=config.evaluation_protocol
            child_payload.setdefault('task_features',{})['invocation_protocol']=config.invocation_protocol
            child_memory_path.write_text(
                json.dumps(
                    child_payload,
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

        generation_timed_out = False
        optimization_timed_out = False
        evaluation_timed_out = False
        adapter_error: str | None = None
        agent_metadata: dict[str, Any] = {}
        optimization_metadata: dict[str, Any] = {}
        evaluation: dict[str, Any] | None = None
        control_evaluation: dict[str, Any] = {}
        verified_comparison = None
        protected_continuation = None

        reused_start_kernel: str | None = _resolve_starting_kernel(
            config, task_id, task_path
        )
        if archived_paths:
            from dataclasses import asdict
            shutil.copyfile(archived_paths['initial_kernel'], kernel_path)
            shutil.copyfile(archived_paths['generation_metadata'], agent_metadata_path)
            agent_metadata = _read_json(agent_metadata_path)
            generation_code = 0
            (task_artifacts / 'timed_generation_config.json').write_text(json.dumps(asdict(config), indent=2) + '\n')
            (task_logs / 'kernelagent.log').write_text(
                f"Reused timed generation from {archived['source_run']} for seed {config.random_seed}\n")
        elif reused_start_kernel is not None:
            # Paired experiment: reuse a fixed starting kernel so optimization
            # arms share identical starting points (isolating the memory factor
            # from generation variance).
            shutil.copyfile(reused_start_kernel, kernel_path)
            generation_code, generation_timed_out = 0, False
            agent_metadata = {
                "success": True,
                "route": "reused_start_kernel",
                "start_kernel": str(reused_start_kernel),
            }
            (task_logs / "kernelagent.log").write_text(
                f"Reused starting kernel: {reused_start_kernel}\n",
                encoding="utf-8",
            )
            if config.evaluation_protocol in ('semantic-v2','semantic-v3'):
                from kernelbench_runner.project_test import build_kernelagent_test_from_path
                validation_dir=task_artifacts/'reused_start_validation'
                validation_dir.mkdir()
                shutil.copy2(kernel_path,validation_dir/'kernel.py')
                test_path=validation_dir/'contract_test.py'
                test_path.write_text(build_kernelagent_test_from_path(task_path,seed=config.random_seed,evaluation_protocol=config.evaluation_protocol,num_correct_trials=config.num_correct_trials,invocation_protocol=config.invocation_protocol))
                generation_code,generation_timed_out=_run_child(
                    [sys.executable,str(test_path)],cwd=validation_dir,env=env,
                    log_path=task_logs/'reused_start_validation.log',timeout_s=config.agent_test_timeout_s)
                agent_metadata['success']=generation_code==0 and not generation_timed_out
                agent_metadata['verification_contract']=config.evaluation_protocol
                if not agent_metadata['success']:
                    agent_metadata['error']='Saved starting candidate failed semantic-v2; no replacement selected'
        else:
            generation_command = [
                sys.executable,
                "-m",
                "kernelbench_runner.generate_one",
                "--problem",
                str(task_path),
                "--model",
                config.model,
                "--candidate-count",
                str(config.candidate_count),
                "--cpu-worker-limit",
                str(config.cpu_worker_limit),
                "--search-budget",
                str(config.search_budget),
                "--llm-timeout-s",
                str(config.llm_timeout_s),
                "--test-timeout-s",
                str(config.agent_test_timeout_s),
                "--kernel-output",
                str(kernel_path),
                "--metadata-output",
                str(agent_metadata_path),
                "--seed",
                str(config.random_seed),
            ]
            if not config.generation_project_contract:
                generation_command.append("--no-project-contract")
            if config.generation_selection_protocol != 'legacy':
                # Separate file contains only real RunnerConfig fields, unlike
                # the annotated public run config. No credential values.
                timed_config = task_artifacts / 'timed_generation_config.json'
                from dataclasses import asdict
                timed_config.write_text(json.dumps(asdict(config), indent=2) + '\n')
                generation_command.extend(['--timed-generation-config', str(timed_config)])
            if config.generation_selection_protocol != 'legacy':
                generation_command.extend(
                    [
                        "--run-id",
                        run_id,
                        "--task-id",
                        str(task_id),
                        "--task-name",
                        task_name,
                    ]
                )
            generation_code, generation_timed_out = _run_child(
                generation_command,
                cwd=REPO_ROOT,
                env=env,
                log_path=task_logs / "kernelagent.log",
                timeout_s=config.generation_timeout_s,
            )
            agent_metadata = _read_json(agent_metadata_path)
            if (config.generation_selection_protocol == 'timed-all-v1'
                    and (generation_timed_out or agent_metadata.get('infrastructure_error')
                         or agent_metadata.get('route') != 'kernelagent_timed_all'
                         or (agent_metadata.get('details') or {}).get('status') != 'completed'
                         or type(agent_metadata.get('success')) is not bool
                         or generation_code != (0 if agent_metadata.get('success') else 1)
                         or (agent_metadata.get('success') and not kernel_path.is_file()))):
                raise RuntimeError('Timed generation held; preserve original task/candidate evidence and inspect original handles; no continuation/replacement')
        agent_success = bool(
            generation_code == 0
            and agent_metadata.get("success")
            and kernel_path.is_file()
        )

        # Optional hardware-guided optimization stage.  It runs in its own
        # process (the GPU is not yet initialized) and only replaces the
        # generated kernel when it finds a verified-faster best candidate.
        if agent_success and config.optimize:
            optimized_kernel_path = task_artifacts / "kernel_function_optimized.py"
            optimization_result_path = task_artifacts / "optimization_result.json"
            optimization_command = [
                sys.executable,
                "-m",
                "kernelbench_runner.optimize_one",
                "--problem",
                str(task_path),
                "--kernel",
                str(kernel_path),
                "--output",
                str(optimized_kernel_path),
                "--metadata-output",
                str(optimization_result_path),
                "--log-dir",
                str(task_logs / "optimization"),
                "--model",
                config.model,
                "--strategy",
                config.optimization_strategy,
                "--rounds",
                str(config.optimization_rounds),
                "--top-kernels",
                str(config.optimization_top_kernels),
                "--bottlenecks",
                str(config.optimization_bottlenecks),
                "--max-no-improvement",
                str(config.optimization_max_no_improvement),
                "--gpu-id",
                str(config.gpu_id),
                '--seed',
                str(config.random_seed),
            ]
            for architecture in config.gpu_arch:
                optimization_command.extend(["--gpu-arch", architecture])
            if config.optimization_pair_protocol != 'off':
                optimization_command.extend(['--pair-config', str(task_artifacts / 'timed_generation_config.json')])
            if admission_wait is not None and agent_metadata.get('route') == 'kernelagent_timed_all':
                generation_proof = archived_paths.get('timed_generation_result',
                    task_artifacts / 'timed_generation' / 'result.json')
                optimization_command.extend(['--verified-initial-generation', str(generation_proof)])
            if memory_config is not None and child_memory_path is not None:
                optimizer_memory_path = child_memory_path
                if protect_optimizer:
                    optimizer_memory_path = task_artifacts / "ordinary_memory_config.json"
                    optimizer_memory_path.write_text(json.dumps(dict(
                        child_payload, mode='collect', semantic_selection_protocol='off',
                        semantic_pool_protocol='score-prefix-v1', proposal_evidence_protocol='off',
                        source_context_protocol='off', hypothesis_control='linked',
                    ), indent=2) + '\n')
                optimization_command.extend(
                    [
                        "--memory-config",
                        str(optimizer_memory_path),
                    ]
                )
            if memory_config is not None or config.optimization_pair_protocol != 'off':
                optimization_command.extend(
                    [
                        "--run-id",
                        run_id,
                        "--task-id",
                        str(task_id),
                        "--task-name",
                        task_name,
                    ]
                )
            optimization_log = task_logs / "optimization.log"

            def run_ordinary_optimization():
                _, timed_out = _run_child(
                    optimization_command, cwd=REPO_ROOT, env=env,
                    log_path=optimization_log, timeout_s=config.optimization_timeout_s,
                )
                return _read_json(optimization_result_path), timed_out

            if archived_paths:
                shutil.copyfile(archived_paths['ordinary_kernel'], optimized_kernel_path)
                shutil.copyfile(archived_paths['ordinary_optimization_result'], optimization_result_path)
                optimization_metadata = _read_json(optimization_result_path)
                optimization_log.write_text(f"Reused ordinary optimizer from {archived['source_run']}\n")
            else:
                optimization_metadata, optimization_timed_out = run_ordinary_optimization()
            verification = optimization_metadata.get('verification_failure') or {}
            if (admission_wait is not None and not config.generation_control_path
                    and not optimization_timed_out and verification.get('kind') == 'timeout'
                    and optimization_metadata.get('total_rounds') == 0
                    and not optimized_kernel_path.exists()
                    and optimization_metadata.get('initial_kernel_sha256')
                    == hashlib.sha256(kernel_path.read_bytes()).hexdigest()):
                # Initial verification happens before benchmarking or model calls.
                archive = task_artifacts / 'optimizer_initial_verification_timeout'
                archive.mkdir()
                for artifact in (optimization_result_path, optimization_log, task_logs / 'optimization'):
                    if artifact.exists():
                        artifact.rename(archive / artifact.name)
                check_task_boundary(config.campaign_stop_file, run_dir, task_id,
                                    gpu_id=config.gpu_id, admission_wait=admission_wait)
                optimization_metadata, optimization_timed_out = run_ordinary_optimization()
            from .optimization_process import check_outcome
            check_outcome(config, optimization_metadata, timed_out=optimization_timed_out)
            if optimized_kernel_path.is_file():
                kernel_path = optimized_kernel_path
            if config.memory_verified_rules and task_id in config.memory_held_out_ids:
                stage_status = optimization_stage_status(True, agent_success, optimization_metadata, optimization_timed_out)
                if not stage_status['valid_for_effect_comparison'] or not optimized_kernel_path.is_file():
                    raise RuntimeError(f'Ordinary optimization did not complete on held-out task {task_id}')
                from .verified_memory import compare
                print(f'[{stage}] task {task_id}: starting paired rule comparison', flush=True)
                kernel_path, verified_comparison = compare(
                    _run_child, config, env, task_path, task_id, runtime, initial_kernel_path,
                    optimized_kernel_path, binding, optimization_command, task_artifacts,
                    optimization_metadata=optimization_metadata,
                    frozen_baseline=frozen_baseline,
                )
            if protect_optimizer and (common_start or task_id not in config.memory_folds[0]):
                stage_status = optimization_stage_status(True, agent_success, optimization_metadata, optimization_timed_out)
                if not stage_status['valid_for_effect_comparison'] or not optimized_kernel_path.is_file():
                    raise RuntimeError(f'Ordinary optimization did not complete before protected continuation on task {task_id}')
                from .verified_memory import compare_common_start, compare_optimizer_continuation
                compare_continuation = compare_common_start if common_start else compare_optimizer_continuation
                branch_memory = child_memory_path
                if common_start and not binding["task_ids"]:
                    branch_memory = (optimizer_memory_path if child_memory_path is not None
                                     and (config.common_start_extra_rounds > 1
                                          or config.common_start_trial_protocol) else None)
                archive_options = ({
                    'archived_start': archived_paths['common_start'],
                    'archived_control': archived.get('compatible_control'),
                } if archived_paths else {})
                if (common_start and interrupted_optimizer.get('task_id') == task_id):
                    archive_options['replay'] = interrupted_optimizer
                kernel_path, protected_continuation = compare_continuation(
                    _run_child, config, env, task_path, task_id, optimized_kernel_path,
                    binding if child_memory_path is not None else None, branch_memory,
                    optimization_command, task_artifacts, **archive_options,
                )

        if agent_success:
            try:
                kernel_source = kernel_path.read_text(encoding="utf-8")
                reference_source = task_path.read_text(encoding="utf-8")
                modelnew_source = wrap_kernel_as_modelnew(
                    reference_source, kernel_source, invocation_protocol=config.invocation_protocol
                )
                modelnew_path.write_text(modelnew_source, encoding="utf-8")
            except Exception as exc:
                adapter_error = f"{exc.__class__.__name__}: {exc}"

        if agent_success and adapter_error is None:
            evaluation_command = [
                sys.executable,
                "-m",
                "kernelbench_runner.evaluate_one",
                "--problem",
                str(task_path),
                "--modelnew",
                str(modelnew_path),
                "--output",
                str(evaluation_path),
                "--seed",
                str(config.random_seed),
                "--num-correct-trials",
                str(config.num_correct_trials),
                "--warmup-ms",
                str(config.benchmark_warmup_ms),
                "--rep-ms",
                str(config.benchmark_rep_ms),
                "--gpu-lock-id",
                str(config.gpu_id),
                "--allow-tf32",
                str(int(config.correctness_allow_tf32)),
                "--evaluation-protocol",
                config.evaluation_protocol,
                "--benchmark-cache-policy",
                config.benchmark_cache_policy,
            ]
            for architecture in config.gpu_arch:
                evaluation_command.extend(["--gpu-arch", architecture])
            from .generation_control import action as controlled_action
            with controlled_action('final_evaluation', evaluation_path, config=config):
                evaluation_code, evaluation_timed_out = _run_final_evaluation(
                    evaluation_command, config=config, env=env, output=evaluation_path,
                    log_path=task_logs / "kernelagent_benchmark.log", task_id=task_id,
                    admission_wait=admission_wait,
                )
                if config.generation_control_path and (evaluation_code != 0 or evaluation_timed_out):
                    raise RuntimeError('Controlled final evaluation process failed/timed out')
                if config.generation_control_path:
                    from .completion import completed_evaluation
                    checked = _read_json(evaluation_path)
                    if checked.get('evaluation_complete') is not True:
                        raise RuntimeError('Controlled final evaluation omitted completed evidence')
                    if checked.get('correct') is True and not completed_evaluation(checked, config, task_path, modelnew_path):
                        raise RuntimeError('Controlled final evaluation failed complete-evidence audit')
            evaluation = _read_json(evaluation_path)
            if evaluation_timed_out and evaluation:
                from .completion import completed_evaluation
                if completed_evaluation(evaluation,config,task_path,modelnew_path):
                    evaluation.setdefault('metadata',{})['process_cleanup_timeout']={'accepted_complete_payload':True,'outer_limit_s':config.evaluation_timeout_s}
                    evaluation_timed_out=False
                    evaluation_code=0

            if evaluation_code not in (0, None) and not evaluation:
                evaluation = {
                    "error": f"KernelAgent benchmark exited with status {evaluation_code}"
                }
            adopted_rule = verified_comparison and verified_comparison['memory_adopted']
            adopted_continuation = protected_continuation and protected_continuation['adopted']
            if ((adopted_rule or adopted_continuation)
                    and evaluation.get('evaluation_complete') is True
                    and evaluation.get('correct') is False
                    and not evaluation.get('oom')):
                folder = task_artifacts / ('verified_rule_comparison' if adopted_rule else 'protected_continuation')
                modelnew_path.replace(folder / 'rejected_final_model.py')
                evaluation_path.replace(folder / 'rejected_final_evaluation.json')
                kernel_path = optimized_kernel_path
                modelnew_path.write_text(wrap_kernel_as_modelnew(
                    reference_source, kernel_path.read_text(), invocation_protocol=config.invocation_protocol))
                evaluation_code, evaluation_timed_out = _run_final_evaluation(
                    evaluation_command, config=config, env=env, output=evaluation_path,
                    log_path=task_logs / 'kernelagent_benchmark_fallback.log', task_id=task_id,
                    admission_wait=admission_wait,
                )
                evaluation = _read_json(evaluation_path)
                from .resume_prefix import _atomic_json
                if adopted_rule:
                    verified_comparison.update(memory_adopted=False, final_evaluation_fallback=True)
                    ratios = verified_comparison['retained_ratios']
                    ratios['memory'] = 1.0
                    if verified_comparison.get('identical_start') or verified_comparison.get('identical_candidate'):
                        ratios['control'] = 1.0
                    verified_comparison['memory_reduction_vs_control'] = 1 - 1.0 / ratios['control']
                    _atomic_json(folder / 'decision.json', verified_comparison)
                else:
                    protected_continuation.update(adopted=False, retained_ratio=1.0, final_evaluation_fallback=True)
                    _atomic_json(folder / 'decision.json', protected_continuation)

            if (common_start and protected_continuation is not None
                    and not protected_continuation['common_start_control'].get('archived_control_reused')):
                from .completion import completed_evaluation
                from .resume_prefix import _atomic_json
                folder = task_artifacts / 'protected_continuation'
                control = protected_continuation['common_start_control']
                control_kernel = folder / 'memory_off' / 'candidate.py'
                control_choices = [control_kernel, optimized_kernel_path] if control['adopted'] else [optimized_kernel_path]
                for index, endpoint in enumerate(control_choices):
                    if endpoint.read_bytes() == kernel_path.read_bytes():
                        control_evaluation = evaluation
                        control_timeout = evaluation_timed_out
                        control_output = evaluation_path
                        control_model = modelnew_path
                    else:
                        control_model = folder / f'control_model_{index}.py'
                        control_output = folder / f'control_evaluation_{index}.json'
                        control_model.write_text(wrap_kernel_as_modelnew(
                            reference_source, endpoint.read_text(), invocation_protocol=config.invocation_protocol))
                        command = list(evaluation_command)
                        command[command.index('--modelnew') + 1] = str(control_model)
                        command[command.index('--output') + 1] = str(control_output)
                        _, control_timeout = _run_final_evaluation(
                            command, config=config, env=env, output=control_output,
                            log_path=task_logs / f'control_evaluation_{index}.log', task_id=task_id,
                            admission_wait=admission_wait,
                        )
                        control_evaluation = _read_json(control_output)
                        if control_timeout and completed_evaluation(control_evaluation, config, task_path, control_model):
                            control_timeout = False
                    if index:
                        control.update(adopted=False, retained_ratio=1.0, final_evaluation_fallback=True)
                    if (control_evaluation.get('evaluation_complete') is not True
                            or control_evaluation.get('correct') is not False or control_evaluation.get('oom')):
                        break
                control_status = _result_status(True, control_evaluation, False, control_timeout, None)
                if control_status == 'passed' and not completed_evaluation(
                        control_evaluation, config, task_path, control_model):
                    raise RuntimeError(f'Incomplete final control evaluation evidence: {control_output}')
                control['final_evaluation'] = {
                    'evaluation_status': control_status, 'path': str(control_output),
                    'sha256': hashlib.sha256(control_output.read_bytes()).hexdigest() if control_output.is_file() else None,
                    'correct': control_evaluation.get('correct'),
                    'candidate_latency_ms': control_evaluation.get('candidate_latency_ms'),
                    'endpoint_sha256': hashlib.sha256(endpoint.read_bytes()).hexdigest(),
                }
                _atomic_json(folder / 'decision.json', protected_continuation)

        compile_success = (
            bool(evaluation["compiled"]) if evaluation and "compiled" in evaluation else None
        )
        runtime_success = (
            bool(evaluation["runtime_success"])
            if evaluation and "runtime_success" in evaluation
            else None
        )
        correct = bool(evaluation["correct"]) if evaluation and "correct" in evaluation else None
        baseline_latency = (
            _positive_float(evaluation.get("baseline_latency_ms")) if evaluation else None
        )
        candidate_latency = (
            _positive_float(evaluation.get("candidate_latency_ms"))
            if evaluation
            else None
        )
        speedup = (
            _positive_float(evaluation.get("speedup")) if evaluation else None
        )
        errors = [
            item
            for item in (
                agent_metadata.get("error"),
                adapter_error,
                (evaluation.get("error") or evaluation.get("fatal_error"))
                if evaluation
                else None,
                (
                    f"Generation timed out after {config.generation_timeout_s}s"
                    if generation_timed_out
                    else None
                ),
                (
                    f"KernelAgent benchmark timed out after {config.evaluation_timeout_s}s"
                    if evaluation_timed_out
                    else None
                ),
                (
                    f"optimization: {optimization_metadata.get('error')}"
                    if config.optimize
                    and optimization_metadata
                    and not optimization_metadata.get("optimized")
                    else None
                ),
                (
                    f"Optimization timed out after {config.optimization_timeout_s}s"
                    if optimization_timed_out
                    else None
                ),
            )
            if item
        ]
        status = _result_status(
            agent_success,
            evaluation,
            generation_timed_out,
            evaluation_timed_out,
            adapter_error,
        )
        result = TaskResult(
            task_id=task_id,
            task_name=task_name,
            agent_success=agent_success,
            compile_success=compile_success,
            runtime_success=runtime_success,
            correct=correct,
            baseline_latency_ms=baseline_latency,
            candidate_latency_ms=candidate_latency,
            speedup=speedup,
            iterations=_agent_iterations(agent_metadata),
            candidate_count=_agent_candidate_count(agent_metadata),
            llm_calls=None,
            elapsed_time_s=round(time.perf_counter() - started, 3),
            evaluation_status=status,
            route=agent_metadata.get("route"),
            error="; ".join(str(item) for item in errors) or None,
            metadata={
                "kernelagent": agent_metadata,
                "benchmark": evaluation or {},
                "optimization": optimization_metadata or {},
                'optimization_stage': optimization_stage_status(
                    config.optimize, agent_success, optimization_metadata, optimization_timed_out),
                "start_kernel": {
                    "reused": reused_start_kernel is not None,
                    "source": reused_start_kernel,
                },
                "llm_calls_note": (
                    "KernelAgent does not expose aggregate LLM call counts "
                    "in its current result API"
                ),
                "beam_width_note": (
                    "Recorded for reproducibility; OptimizationManager beam "
                    "search runs only when optimize is enabled (beam_width maps "
                    "to optimization_top_kernels)"
                ),
            },
            artifacts={
                "kernel_function": str(kernel_path) if kernel_path.is_file() else "",
                "modelnew": str(modelnew_path) if modelnew_path.is_file() else "",
                "kernelagent_log": str(task_logs / "kernelagent.log"),
                "kernelagent_benchmark_log": str(task_logs / "kernelagent_benchmark.log"),
                "kernelagent_result": str(agent_metadata_path),
                "kernelagent_benchmark_result": str(evaluation_path),
                "optimization_log": str(task_logs / "optimization.log"),
                "optimization_result": str(task_artifacts / "optimization_result.json"),
                "optimized_kernel_function": str(
                    task_artifacts / "kernel_function_optimized.py"
                ),
                "memory_config": (
                    str(child_memory_path) if child_memory_path is not None else ""
                ),
                "generation_memory_retrievals": (
                    str(generation_retrievals_path)
                    if generation_retrievals_path is not None
                    else ""
                ),
            },
        )
        result_path = task_artifacts / "task_result.json"
        if verified_comparison is not None:
            result.metadata['verified_rule_comparison'] = verified_comparison
        if protected_continuation is not None:
            result.metadata['protected_continuation'] = protected_continuation
        if archived_paths:
            result.metadata['archived_baseline'] = {
                'source_run': archived['source_run'],
                'manifest_path': config.common_start_reuse_path,
                'manifest_sha256': config.common_start_reuse_sha256,
                'original_common_start_sha256': archived['common_start']['sha256'],
                'ordinary_kernel_sha256': archived['ordinary_kernel']['sha256'],
                'reused_control': bool((protected_continuation or {}).get(
                    'common_start_control', {}).get('archived_control_reused')),
            }

        oom_evidence = []
        for evidence in task_artifacts.glob('timed_generation/slot_*/verification/verification_passes.json'):
            text = evidence.read_text()
            if 'OutOfMemoryError' in text or 'CUDA out of memory' in text:
                oom_evidence.append(str(evidence))
        if any('out of memory' in str(v).lower() for v in
               ((evaluation or {}).get('error'), (evaluation or {}).get('fatal_error'), agent_metadata.get('error'))):
            oom_evidence.append('task_evaluation_or_agent_error')
        if control_evaluation.get('oom') or any('out of memory' in str(control_evaluation.get(key)).lower()
                                                for key in ('error', 'fatal_error')):
            oom_evidence.append('common_start_control_evaluation')
        if config.campaign_stop_file and oom_evidence:
            from .resume_prefix import _atomic_json
            request = {'reason': 'gpu_oom_requires_inspection', 'task_id': task_id,
                       'evidence': oom_evidence, 'experience_committed': False}
            result.metadata['infrastructure_contamination'] = request
            result_path.write_text(json.dumps(result.to_dict(), indent=2) + '\n')
            with results_path.open('a') as log:
                log.write(json.dumps(result.to_dict()) + '\n')
            _atomic_json(Path(config.campaign_stop_file), request)
            raise RuntimeError(f'GPU OOM on task {task_id}: evidence retained; no experience committed')

        if config.campaign_stop_file and Path(config.campaign_stop_file).exists():
            request = _read_json(Path(config.campaign_stop_file))
            if request.get('reason') == 'gpu_ownership_monitor_conflict':
                result.metadata['infrastructure_contamination'] = request
                result_path.write_text(json.dumps(result.to_dict(), indent=2) + '\n')
                raise RuntimeError('GPU ownership conflict: task evidence retained; no experience committed')

        if memory_config is not None and write_store is not None:
            try:
                rule_verification = None
                if (config.memory_verified_rules and task_id not in config.memory_held_out_ids
                        and status == 'passed' and optimization_metadata.get('runtime_improved') is True):
                    from .verified_memory import qualify
                    print(f'[{stage}] task {task_id}: checking observed edits for qualification', flush=True)
                    qualification, rule_verification = qualify(
                        _run_child, config, env, task_path, task_id, runtime, initial_kernel_path,
                        kernel_path, task_artifacts,
                        optimization_metadata=optimization_metadata,
                    )
                    result.metadata['verified_rule_qualification'] = qualification
                    if config.campaign_stop_file and _read_json(Path(config.campaign_stop_file)).get(
                        'reason'
                    ) == 'gpu_ownership_monitor_conflict':
                        raise RuntimeError('GPU ownership conflict during rule qualification')
                compatibility = _compat_from_evaluation(
                    evaluation, config, build_compatibility=memory_build_compatibility
                )
                ingest_kwargs = dict(
                    memory_config=memory_config,
                    run_id=run_id,
                    task_id=task_id,
                    task_name=task_name,
                    task_path=task_path,
                    result_dict=result.to_dict(),
                    agent_metadata=agent_metadata,
                    optimization_metadata=optimization_metadata,
                    compatibility=compatibility,
                    write_store=write_store,
                    generation_retrievals_path=generation_retrievals_path,
                    rule_verification=rule_verification,
                )
                if config.memory_folds:
                    memory_info = _blocked_ingest(config, task_id, pending_memory, ingest_kwargs)
                    memory_info['snapshot_version_used'] = binding['memory_version']
                    memory_info['snapshot_source_ids'] = binding['task_ids']
                else:
                    memory_info = _ingest_task_memory(**ingest_kwargs)
                result.metadata["memory"] = memory_info
            except Exception as exc:  # memory must not break the run
                result.metadata["memory"] = {
                    "error": f"{exc.__class__.__name__}: {exc}"
                }
                if config.memory_folds:
                    raise RuntimeError('Blocked ingestion failed; no subsequent task') from exc

        result_path.write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with results_path.open("a", encoding="utf-8") as results_file:
            results_file.write(
                json.dumps(result.to_dict(), ensure_ascii=False) + "\n"
            )
        print(
            f"[{task_id}] {task_name}: {status}"
            + (f" ({speedup:.3f}x)" if speedup is not None else "")
        )

        if config.memory_distillation_protocol != 'off' and result.metadata.get('memory', {}).get('error'):
            raise RuntimeError(f'Distillation treatment failed on task {task_id}; evidence retained for inspection')
        if config.generation_control_path and result.metadata.get('memory', {}).get('error'):
            from .generation_control import Control
            Control(config.generation_control_path, config.generation_control_sha256).hold('Memory ingestion failed; evidence retained')
            raise RuntimeError('Controlled memory ingestion failed; no subsequent task')

        if config.fair_comparison and agent_metadata.get('infrastructure_error'):
            raise RuntimeError(f"LLM infrastructure failure on task {task_id}: {agent_metadata.get('error')}")

        # Persist evidence before stopping; do not start another task during the
        # monitor's 60-second interval after a broken optimization treatment.
        if config.fair_comparison and config.optimize and agent_success:
            stage = result.metadata.get("optimization_stage") or {}
            if not stage.get("valid_for_effect_comparison"):
                raise RuntimeError(f"Optimization stage failed on task {task_id}: {stage.get('status')}")

        if task_id == config.pause_after_task_id and task_id != config.task_ids[-1]:
            if pending_memory:
                raise RuntimeError('Cannot pause with a partially committed source fold')
            from .resume_prefix import save_blocked_checkpoint
            checkpoint = save_blocked_checkpoint(config, run_dir, task_paths)
            print(f"Paused after task {task_id}; next task {checkpoint['next_task_id']}", flush=True)
            return run_dir

    if restored is not None:
        from .resume_prefix import _atomic_json
        _atomic_json(run_dir / 'checkpoint_state.json', {'status': 'completed'})
    return run_dir
