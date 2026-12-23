"""Qualify observed optimizer edits and try them beside ordinary exploration."""

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import shutil
import random
from statistics import geometric_mean, median
import sys

from kernel_memory.collector import read_jsonl
from kernel_memory.experience_v5 import promotion
from kernel_memory.store import MemoryStore
from kernel_memory.verified_extrema import KIND as EXTREMA_KIND, operator as extrema_operator
from kernel_memory.verified_rules import KIND, apply, digest, extract, identity, workload

from .config import (
    COMMON_START_OPTIMIZER_ADOPTION, PROTECTED_OPTIMIZER_ADOPTION,
    PROTECTED_RULE_ADOPTION, REPO_ROOT,
)
from .resume_prefix import _atomic_json


PROFILE_LIMITS = {"dram_pct": 15.0, "barrier_pct": 15.0, "long_scoreboard_pct": 20.0}


def initial_profile(optimization_metadata, initial):
    directory = (optimization_metadata.get("memory") or {}).get("evidence_dir")
    if not directory:
        return None
    expected = digest(initial.read_text())
    path = Path(directory) / "optimization_attempts.jsonl"
    for row in read_jsonl(path):
        for attempt in row.get("attempts", []):
            state = attempt.get("before_state") or {}
            attribution = state.get("profile_attribution") or {}
            if (state.get("source_sha256") != expected or state.get("status") != "observed"
                    or attribution.get("version") != "launch-attribution-v1"
                    or attribution.get("launch_count") != 1
                    or attribution.get("capture_complete") is not True):
                continue
            metrics = state.get("metrics") or {}
            signature = {name: metrics.get(name) for name in PROFILE_LIMITS}
            if all(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 100
                   for value in signature.values()):
                return {"metrics": signature, "kernel_sha256": expected, "evidence": str(path)}
    return None


def profiles_match(source, target):
    return source is not None and all(
        abs(target["metrics"][name] - source["metrics"][name]) <= limit
        for name, limit in PROFILE_LIMITS.items()
    )


def adoption_threshold(noise_log_bound):
    return max(-math.log1p(-0.0025), 2 * noise_log_bound)


def source_continuation_timing(decision, task_id):
    """Recover paired source timings for an adopted change or a reproduced slowdown."""
    if (decision.get("protocol") != COMMON_START_OPTIMIZER_ADOPTION
            or decision.get("status") != "measured" or decision.get("final_evaluation_fallback")
            or len(decision.get("measurements", ())) != 2
            or len(decision.get("candidate_ratios", ())) != 2):
        return None
    adopted = decision["adopted"]
    if not adopted and not all(math.log(ratio) > decision["noise_log_bound"]
                               for ratio in decision["candidate_ratios"]):
        return None
    from .semantic_v3 import IMPLEMENTATION_SHA256

    parent = decision["ordinary_incumbent_sha256"]
    candidate = decision["finalist_sha256"]
    if parent == candidate:
        raise ValueError("Compared source timing has identical kernel hashes")
    candidate_condition = identity({
        "protocol": PROTECTED_OPTIMIZER_ADOPTION, "task": task_id, "incumbent": parent,
        "candidate": candidate, "snapshot": decision["snapshot_version"],
    })
    null_condition = identity({"task_id": task_id, "common_start_sha256": decision["common_start_sha256"]})
    sessions = []
    pairs = []
    for path, source, condition in [
        (decision["same_code_null"], parent, null_condition),
        *((path, candidate, candidate_condition) for path in decision["measurements"]),
    ]:
        raw = Path(path).read_bytes()
        timing = json.loads(raw)
        before, after = timing["parent_samples_ms"], timing["candidate_samples_ms"]
        if (timing.get("semantic_passed") is not True or timing.get("paired_alternating") is not True
                or timing.get("evaluation_protocol") != "semantic-v3"
                or timing.get("verification_implementation_sha256") != IMPLEMENTATION_SHA256
                or timing.get("precision") != "fp32_ieee_v2"
                or (timing.get("parent_sha256"), timing.get("candidate_sha256")) != (parent, source)
                or timing.get("condition_sha256") != condition or not timing.get("session_id")
                or len(before) != len(after) or len(before) < 3
                or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in before + after)):
            raise ValueError(f"Unbound source timing evidence: {path}")
        sessions.append({"id": timing["session_id"], "sha256": hashlib.sha256(raw).hexdigest()})
        pairs.append((before, after))
    noise = max(abs(math.log(after / before)) for before, after in zip(*pairs[0]))
    ratios = [median(after) / median(before) for before, after in pairs[1:]]
    threshold = adoption_threshold(noise)
    expected_retained = geometric_mean(ratios) if adopted else 1.0
    if (len({session["id"] for session in sessions}) != 3
            or ratios != decision["candidate_ratios"]
            or threshold != decision["adoption_log_threshold"]
            or expected_retained != decision["retained_ratio"]
            or (adopted and any(-math.log(ratio) < threshold for ratio in ratios))
            or (not adopted and any(math.log(ratio) <= noise for ratio in ratios))):
        raise ValueError("Source timing does not reproduce the continuation decision")
    return {"parent_sha256": parent, "candidate_sha256": candidate,
            "candidate_over_parent": ratios, "adoption_log_threshold": threshold,
            "timing_sessions": sessions,
            **({"noise_log_bound": noise} if not adopted else {})}


def _measure(run_child, config, env, problem, parent, candidate, condition, seed, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "scripts.measure_memory_pair", "--evaluation-protocol", "semantic-v3",
        "--problem", str(problem), "--parent", str(parent), "--candidate", str(candidate),
        "--condition-sha256", condition, "--seed", str(seed), "--output", str(output),
    ]
    if config.memory_verified_adoption_protocol == COMMON_START_OPTIMIZER_ADOPTION and parent == candidate:
        command.append("--reuse-identical-check")
    process_log = output.with_suffix(".process.log")
    timeout = config.evaluation_timeout_s
    if config.memory_verified_adoption_protocol == COMMON_START_OPTIMIZER_ADOPTION and parent != candidate:
        from scripts.measure_memory_pair import PAIRED_TIMING_TIMEOUT_S
        timeout = max(timeout, PAIRED_TIMING_TIMEOUT_S)
    from .campaign_budget import WAIT_FOR_ASSIGNED_GPU_ENV, check_task_boundary, gpu_contention_after_oom
    from threading import Event

    wait = (Event() if config.campaign_stop_file and not config.generation_control_path
            and env.get(WAIT_FOR_ASSIGNED_GPU_ENV) == '1' else None)
    task_id = int(problem.name.split('_', 1)[0]) if wait is not None else None
    attempt = 0
    while True:
        if wait is not None:
            check_task_boundary(config.campaign_stop_file, output.parent, task_id,
                                gpu_id=config.gpu_id, admission_wait=wait)
        code, timed_out = run_child(command, cwd=REPO_ROOT, env=env, log_path=process_log,
                                    timeout_s=timeout)
        if wait is None or timed_out or code == 0:
            break
        checks = json.loads(output.read_text()).get('checks', {}) if output.is_file() else {}
        logs = {process_log, *(Path(value['log']) for value in checks.values() if 'log' in value)}
        contention = gpu_contention_after_oom(config.gpu_id, '\n'.join(
            log.read_text() for log in logs if log.is_file()))
        if contention is None:
            break
        attempt += 1
        archived = output.parent / f'{output.stem}_external_oom_{attempt:02d}'
        archived.mkdir()
        for artifact in {output, *logs, *output.parent.glob(f'{output.stem}_*_semantic')}:
            if artifact.exists():
                artifact.rename(archived / artifact.name)
        _atomic_json(archived / 'retry.json', {'task_id': task_id, 'attempt': attempt,
            'parent_sha256': digest(parent.read_text()), 'candidate_sha256': digest(candidate.read_text()),
            'condition_sha256': condition, 'seed': seed, **contention})
    if timed_out or code not in (0, 1) or not output.is_file():
        raise RuntimeError(f"Verified-rule measurement did not complete: {process_log}")
    data = json.loads(output.read_text())
    if data.get("checks", {}).get("parent", {}).get("passed") is not True:
        raise RuntimeError(f"Verified-rule reference failed semantic-v3: {output}")
    if code == 1:
        candidate_log = Path(data["checks"]["candidate"]["log"])
        if any(marker in candidate_log.read_text().lower()
               for marker in ("out of memory", "contract test timed out", "cuda driver error")):
            raise RuntimeError(f"Verified-rule candidate hit an infrastructure error: {candidate_log}")
        return data
    if (data.get("semantic_passed") is not True or data.get("paired_alternating") is not True
            or data.get("seed") != seed or data.get("condition_sha256") != condition
            or data.get("parent_sha256") != digest(parent.read_text())
            or data.get("candidate_sha256") != digest(candidate.read_text())):
        raise RuntimeError(f"Verified-rule timing evidence differs from the request: {output}")
    return data


def qualify(run_child, config, env, problem, task_id, runtime, initial, winner, artifact_dir,
            *, optimization_metadata):
    """Offer at most one isolated bundle per successful source task."""
    parent = initial.read_text()
    original = winner.read_text()
    problem_source = problem.read_text()
    condition = workload(problem_source, runtime)
    operator = extrema_operator(problem_source)
    rule = extract(parent, original, condition, operator=operator)
    if rule is None:
        return {"status": "no_supported_edit"}, None
    profile = initial_profile(optimization_metadata, initial)
    if profile is None:
        return {"status": "source_profile_unavailable"}, None
    patched = apply(rule, parent, condition, operator=operator)
    if patched is None:
        raise RuntimeError("Extracted rule does not replay on its own source")
    folder = artifact_dir / "rule_qualification"
    folder.mkdir()
    candidate = folder / "candidate.py"
    candidate.write_text(patched)
    experience = {
        "parent_sha256": digest(parent), "candidate_sha256": digest(patched),
        "verification_contract": config.evaluation_protocol,
        "condition_sha256": identity({
            "rule": rule, "task": task_id, "problem_sha256": digest(problem.read_text()),
            "namespace": config.memory_namespace_id, "gpu_id": config.gpu_id, "profile": profile["metrics"],
        }),
    }
    repeats = []
    for index in range(3):
        output = folder / f"session_{index}.json"
        data = _measure(run_child, config, env, problem, initial, candidate, experience["condition_sha256"],
                        config.random_seed + index, output)
        repeats.append({"artifact": str(output), "sha256": digest(output.read_text())})
        if not data["semantic_passed"]:
            return {"status": "source_incorrect", "rule": rule, "repeat_evidence": repeats}, None
    audit = promotion(experience, repeats)
    result = {"status": audit["status"], "rule": rule, "audit": audit, "source_profile": profile}
    if not audit["reliable_gain_established"]:
        return result, None
    entry = {
        "experience_id": identity(experience), "kind": KIND, "task_id": task_id,
        "source_winner_sha256": digest(original), "source_problem_sha256": digest(problem.read_text()),
        "source_gpu_id": config.gpu_id, "experience_pair": experience, "rule": rule,
        "repeat_evidence": repeats, "audit": audit, "source_profile": profile,
    }
    return result, entry


def load_frozen_baseline(config):
    """Authorize frozen source-only snapshots for this replicate."""
    expected = config.memory_verified_baseline
    if isinstance(expected, list):
        snapshots = [_load_baseline_snapshot(config, entry) for entry in expected]
        task_ids = [task for snapshot in snapshots for task in snapshot["task_ids"]]
        if len(task_ids) != len(set(task_ids)):
            raise RuntimeError("Frozen baseline snapshots overlap")
        return snapshots
    return _load_baseline_snapshot(config, expected) if expected else None


def _load_baseline_snapshot(config, expected):
    path = Path(expected["path"])
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
        raise RuntimeError("Frozen F1 binding changed")
    binding = json.loads(path.read_text())
    directory = Path(binding["path"])
    if directory.is_symlink() or directory.parent != path.parent or directory.name != path.stem:
        raise RuntimeError("Frozen F1 snapshot path differs from its binding")
    files = {}
    for entry in directory.rglob("*"):
        if entry.is_symlink():
            raise RuntimeError("Unexpected symlink in frozen F1 memory")
        if entry.is_file():
            files[str(entry.relative_to(directory))] = hashlib.sha256(entry.read_bytes()).hexdigest()
    if files != binding["files"] or set(binding["task_ids"]) & set(config.task_ids):
        raise RuntimeError("Frozen F1 files changed or overlap F2/H2")
    previous_run = directory.parent.parent
    original = json.loads((previous_run / "config.json").read_text())
    if (original["random_seed"], original["gpu_id"]) != (config.random_seed, config.gpu_id):
        raise RuntimeError("Frozen F1 snapshot belongs to a different seed/GPU")
    store = MemoryStore(directory, read_only=True, namespace_id=original["memory_namespace_id"])
    if (store.memory_version() != binding["memory_version"]
            or [r["task_id"] for r in store.read_task_results()] != binding["task_ids"]):
        raise RuntimeError("Frozen F1 membership differs from its binding")
    return {**binding, "namespace_id": original["memory_namespace_id"]}


def _select(config, problem, runtime, initial, snapshot, *, target_profile=None):
    problem_source = problem.read_text()
    condition = workload(problem_source, runtime)
    if condition is None:
        return None, None
    store = MemoryStore(snapshot["path"], read_only=True,
                        namespace_id=snapshot.get("namespace_id", config.memory_namespace_id))
    if store.memory_version() != snapshot["memory_version"]:
        raise RuntimeError("Verified-rule snapshot changed")
    source = initial.read_text()
    operator = extrema_operator(problem_source)
    eligible = []
    for entry in store.read_verifications():
        if entry.get("kind") != KIND:
            continue
        if entry["task_id"] not in snapshot["task_ids"] or entry["source_gpu_id"] != config.gpu_id:
            raise RuntimeError("Verified rule has invalid snapshot or GPU provenance")
        if target_profile is not None and not profiles_match(entry.get("source_profile"), target_profile):
            continue
        rule = entry["rule"]
        if (rule["kind"] == EXTREMA_KIND
                and digest(rule["source_kernel"]) != entry["experience_pair"]["candidate_sha256"]):
            raise RuntimeError("Extrema template differs from the verified source")
        patched = apply(rule, source, condition, operator=operator)
        if patched is None:
            continue
        audit = promotion(entry["experience_pair"], entry["repeat_evidence"])
        if not audit["reliable_gain_established"]:
            raise RuntimeError("Verified-rule source evidence failed revalidation")
        eligible.append((audit["lower_speedup_bound"], entry["experience_id"], patched, entry))
    if not eligible:
        return None, None
    best = max(eligible, key=lambda item: item[:2])
    return best[2], best[3]


def _extra_round(run_child, config, env, optimization_command, folder, arm, start, *, allow_invalid_start,
                 memory_path=None, common_start=None, prepare_common_start=False, search_gpu=None, rounds=1):
    """Run one arm's private search, with a shared start when supplied."""
    command = list(optimization_command)
    if "--memory-config" in command:
        i = command.index("--memory-config")
        del command[i:i + 2]
    if memory_path is not None:
        command.extend(["--memory-config", str(memory_path)])
    if common_start is not None:
        command.extend(["--prepare-common-start" if prepare_common_start else "--common-start", str(common_start)])
    if "--pair-config" in command:
        i = command.index("--pair-config") + 1
        pair_config = json.loads(Path(command[i]).read_text())
        pair_config["generation_pair_id"] += "_protected_extra" if rounds == 1 else f"_protected_extra_{rounds}"
        if common_start is not None and not prepare_common_start and config.common_start_feedback_protocol != 'off':
            pair_config["generation_pair_id"] += '_' + config.common_start_feedback_protocol
        if common_start is not None and not prepare_common_start and config.common_start_trial_protocol:
            pair_config["generation_pair_id"] += '_' + config.common_start_trial_protocol
        pair_config["optimization_rounds"] = rounds
        if search_gpu is not None:
            pair_config["gpu_id"] = search_gpu
            pair_config["common_start_aux_gpu_id"] = None
        pair_path = folder / "paired_optimizer_config.json"
        _atomic_json(pair_path, pair_config)
        command[i] = str(pair_path)
    candidate = folder / f"{arm}.py"
    metadata = folder / f"{arm}_metadata.json"
    for flag, value in (("--rounds", str(rounds)), ("--kernel", str(start)), ("--output", str(candidate)),
                        ("--metadata-output", str(metadata)), ("--log-dir", str(folder / f"{arm}_logs"))):
        command[command.index(flag) + 1] = value
    arm_env = dict(env, KERNELAGENT_RESPONSE_CACHE_DIR=str(folder / f"{arm}_cache"))
    if search_gpu is not None:
        from .paired_generation_cache import CONCURRENT_ENV
        command[command.index("--gpu-id") + 1] = str(search_gpu)
        arm_env.update({
            "CUDA_VISIBLE_DEVICES": str(search_gpu),
            "KERNELAGENT_LLM_EVENTS": str(folder / "llm_request_events.jsonl"),
            "KERNELAGENT_RESPONSE_CACHE_EVENTS": str(folder / "llm_response_cache_events.jsonl"),
            CONCURRENT_ENV: "1",
        })
    log = folder / f"{arm}_optimizer.log"
    code, timed_out = run_child(command, cwd=REPO_ROOT, env=arm_env, log_path=log,
                                timeout_s=config.optimization_timeout_s)
    if timed_out or not metadata.is_file():
        raise RuntimeError(f"Independent {arm} optimization did not complete: {log}")
    evidence = json.loads(metadata.read_text())
    detail = {"metadata": str(metadata), "start_sha256": digest(start.read_text())}
    if prepare_common_start:
        if code != 0 or not common_start.is_file() or evidence.get("common_start_prepared") is not True:
            raise RuntimeError(f"Common optimizer diagnosis did not complete: {log}")
        return None, dict(detail, status="prepared")
    if (code == 1 and allow_invalid_start
            and (evidence.get("verification_failure") or {}).get("kind") == "verification_failed"):
        return None, dict(detail, status="initial_verification_failed")
    if code != 0:
        raise RuntimeError(f"Independent {arm} optimization exited with status {code}: {log}")
    return _completed_extra_round(candidate, evidence, detail, metadata, common_start, search_gpu, config.gpu_id,
                                  rounds=rounds, feedback_protocol=config.common_start_feedback_protocol)


def _completed_extra_round(candidate, evidence, detail, metadata, common_start, search_gpu, canonical_gpu, *, rounds=1,
                           feedback_protocol='off'):
    if (not candidate.is_file() or not evidence.get("optimization_stage_completed")
            or evidence.get("total_rounds") != rounds or evidence.get("initial_kernel_sha256") != detail["start_sha256"]):
        raise RuntimeError(f"Independent optimization evidence is incomplete: {metadata}")
    finalist_sha256 = digest(candidate.read_text())
    if finalist_sha256 != evidence.get("best_kernel_sha256"):
        raise RuntimeError(f"Independent finalist does not match optimizer metadata: {metadata}")
    if common_start is not None:
        shared_digest = hashlib.sha256(common_start.read_bytes()).hexdigest()
        if evidence.get("common_start_sha256") != shared_digest:
            raise RuntimeError(f"Optimizer diagnosis changed between branches: {metadata}")
        detail["common_start_sha256"] = shared_digest
    if rounds > 1:
        detail["search_rounds"] = rounds
    if evidence.get('feedback_protocol', 'off') != feedback_protocol:
        raise RuntimeError(f"Independent search used different feedback: {metadata}")
    if feedback_protocol != 'off':
        detail['feedback_protocol'] = feedback_protocol
    return candidate, dict(detail, status="completed", search_gpu_id=search_gpu if search_gpu is not None else canonical_gpu,
                           start_internal_ms=evidence["initial_kernel_time_ms"],
                           best_internal_ms=evidence["best_time_ms"], finalist_sha256=finalist_sha256)


def optimizer_application_trace(folder, incumbent_source, finalist_source, *, rounds=1):
    """Join raw source delivery and the finalist's declared decision by exact evidence."""
    from kernel_memory.semantics import actual_change

    logs = folder / "candidate_logs"
    retrievals = read_jsonl(logs / "optimization_retrievals.jsonl")
    delivered = {
        row["retrieval_id"]: [item["source_id"] for item in row.get("retrieved", [])]
        for row in retrievals if isinstance(row.get("retrieval_id"), str)
    }
    source_ids = list(dict.fromkeys(source for items in delivered.values() for source in items))
    attempts = read_jsonl(logs / "optimization_attempts.jsonl")

    def bound_report(attempt, parent_source):
        report = attempt.get("memory_decision") or {}
        exposure = report.get("exposure") or {}
        retrieval_id = exposure.get("retrieval_id")
        if (retrieval_id in delivered and delivered[retrieval_id] == exposure.get("delivered_source_ids")
                and report.get("parent_code_sha256") == digest(parent_source)):
            return report
        return {}

    matches = []
    for row in attempts:
        for attempt in row.get("attempts", []):
            if (attempt.get("parent_source") != incumbent_source
                    or attempt.get("candidate_source") != finalist_source
                    or attempt.get("passed_verification") is not True):
                continue
            report = bound_report(attempt, incumbent_source)
            if report:
                matches.append(report)
    reported = matches[0] if matches and all(row == matches[0] for row in matches) else {}
    lineage = []
    if rounds > 1 and finalist_source != incumbent_source:
        source = finalist_source
        for row in sorted(attempts, key=lambda row: row["round_num"], reverse=True):
            candidates = [attempt for attempt in row.get("attempts", [])
                          if attempt.get("candidate_source") == source and attempt.get("parent_source")
                          and attempt["parent_source"] != source and attempt.get("passed_verification") is True]
            if len(candidates) != 1:
                continue
            parent = candidates[0]["parent_source"]
            report = bound_report(candidates[0], parent)
            if not lineage:
                reported = report
            lineage.append({"round": row["round_num"], "parent_sha256": digest(parent),
                            "candidate_sha256": digest(source), "memory_report": report})
            source = parent
            if source == incumbent_source:
                break
        if source != incumbent_source:
            lineage = []
            reported = {}
        lineage.reverse()
    change = actual_change(incumbent_source, finalist_source)
    return {
        "delivered_source_ids": source_ids,
        "finalist_report_status": reported.get("status", "ambiguous" if matches else "unbound"),
        "finalist_retrieval_id": (reported.get("exposure") or {}).get("retrieval_id"),
        "finalist_reported_decision": reported.get("decision"),
        **({"finalist_implementation": reported["implementation"]} if "implementation" in reported else {}),
        **({"finalist_lineage": lineage} if rounds > 1 else {}),
        "observed_code_change": {key: change[key] for key in (
            "status", "changed", "action_key", "summary", "observed_facts")},
    }


def _score_optimizer_continuation(run_child, config, env, problem, task_id, incumbent,
                                  candidate, evidence, snapshot, folder, *, shared_null=None):
    decision = {
        "protocol": PROTECTED_OPTIMIZER_ADOPTION,
        "ordinary_incumbent_sha256": digest(incumbent.read_text()), "finalist_sha256": evidence["finalist_sha256"],
        "branch_evidence": evidence, "evidence_dir": str(folder / "candidate_logs"),
        "snapshot_version": snapshot["memory_version"] if snapshot else None,
        "retained_ratio": 1.0, "adopted": False, "measurements": [], "candidate_ratios": [],
    }
    if candidate.read_bytes() == incumbent.read_bytes():
        decision["status"] = "identical"
    else:
        seed = config.random_seed
        condition = identity({"protocol": PROTECTED_OPTIMIZER_ADOPTION, "task": task_id,
                              "incumbent": decision["ordinary_incumbent_sha256"],
                              "candidate": decision["finalist_sha256"],
                              "snapshot": decision["snapshot_version"]})
        if shared_null is None:
            null_path = folder / "null.json"
            null = _measure(run_child, config, env, problem, incumbent, incumbent, condition, seed, null_path)
        else:
            null_path, null = shared_null
        if not null["semantic_passed"]:
            raise RuntimeError(f"Same-code timing null failed: {null_path}")
        noise = max(abs(math.log(b / a)) for a, b in zip(null["parent_samples_ms"], null["candidate_samples_ms"]))
        threshold = adoption_threshold(noise)
        decision.update(status="measured", noise_log_bound=noise, adoption_log_threshold=threshold,
                        same_code_null=str(null_path))
        ratios = decision["candidate_ratios"]
        for offset in (1, 2):
            path = folder / f"session_{offset}.json"
            result = _measure(run_child, config, env, problem, incumbent, candidate, condition, seed + offset, path)
            decision["measurements"].append(str(path))
            if not result["semantic_passed"]:
                decision["status"] = "candidate_incorrect"
                break
            ratios.append(median(result["candidate_samples_ms"]) / median(result["parent_samples_ms"]))
        if len(ratios) == 2 and all(-math.log(ratio) >= threshold for ratio in ratios):
            decision.update(adopted=True, retained_ratio=geometric_mean(ratios))
    decision["memory_application"] = optimizer_application_trace(
        folder, incumbent.read_text(), candidate.read_text(), rounds=evidence.get("search_rounds", 1),
    )
    return decision


def compare_optimizer_continuation(run_child, config, env, problem, task_id, incumbent, snapshot,
                                   memory_path, optimization_command, artifact_dir):
    """Reserve one finalist after ordinary optimization, then verify its utility."""
    folder = artifact_dir / "protected_continuation"
    folder.mkdir()
    candidate, evidence = _extra_round(
        run_child, config, env, optimization_command, folder, "candidate", incumbent,
        allow_invalid_start=False, memory_path=memory_path,
    )
    decision = _score_optimizer_continuation(
        run_child, config, env, problem, task_id, incumbent, candidate, evidence, snapshot, folder,
    )
    _atomic_json(folder / "decision.json", decision)
    return (candidate if decision["adopted"] else incumbent), decision


def load_common_start_reuse(config):
    if not config.common_start_reuse_path:
        return {}
    raw = Path(config.common_start_reuse_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != config.common_start_reuse_sha256:
        raise ValueError('Archived common-start manifest changed')
    manifest = json.loads(raw)
    if manifest.get('version') != 'archived-common-start-baseline-inventory-v1':
        raise ValueError('Unknown archived common-start manifest')
    return manifest['task_seed_entries']


_REUSED_BASELINE_FIELDS = (
    'model', 'api_base_url', 'gpu_id', 'gpu_arch', 'common_start_aux_gpu_id',
    'random_seed', 'candidate_count', 'search_budget', 'cpu_worker_limit',
    'num_correct_trials', 'evaluation_protocol', 'invocation_protocol', 'correctness_allow_tf32',
    'llm_policy', 'llm_retry_policy', 'llm_phase_timeouts_s', 'llm_timeout_s', 'timeout_protocol',
    'generation_project_contract', 'generation_selection_protocol', 'generation_pair_id',
    'generation_timeout_s', 'agent_test_timeout_s', 'evaluation_timeout_s',
    'optimization_pair_protocol', 'optimization_timeout_s', 'optimization_worker_timeout_s',
    'optimization_benchmark_timeout_s', 'optimization_profile_timeout_s', 'optimization_gpu_lock_timeout_s',
    'optimization_strategy', 'optimization_rounds', 'optimization_top_kernels',
    'optimization_bottlenecks', 'optimization_max_no_improvement', 'beam_width',
    'benchmark_warmup_ms', 'benchmark_rep_ms', 'benchmark_cache_policy', 'fair_comparison',
    'compiler_cache_protocol', 'memory_verified_adoption_protocol', 'memory_initial_source_protocol',
    'memory_generation_anchor_protocol', 'memory_source_candidate_protocol',
)


def _reuse_artifact(reference):
    path = Path(reference['path'])
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != reference['sha256']:
        raise ValueError(f'Archived common-start artifact changed: {path}')
    return path


def validate_common_start_reuse(config, problem, task_id, entry):
    """Bind a same-task, pre-treatment archive without loading its memory store."""
    from .project_test import build_kernelagent_test_from_path

    if entry['seed'] != config.random_seed or entry['task_id'] != task_id:
        raise ValueError('Archived common start belongs to another task/seed')
    original = json.loads(_reuse_artifact(entry['frozen_config']).read_bytes())
    if any(original.get(key) != getattr(config, key) for key in _REUSED_BASELINE_FIELDS):
        raise ValueError('Archived common start uses a different ordinary optimizer configuration')
    paths = {name: _reuse_artifact(entry[name]) for name in (
        'initial_kernel', 'generation_metadata', 'timed_generation_result',
        'ordinary_kernel', 'ordinary_optimization_result', 'ordinary_attempts',
        'common_start', 'common_test')}
    original_input = json.loads(paths['timed_generation_result'].with_name('inputs.json').read_bytes())
    generation = json.loads(paths['timed_generation_result'].read_bytes())
    ordinary = json.loads(paths['ordinary_optimization_result'].read_bytes())
    start = json.loads(paths['common_start'].read_bytes())
    problem_sha = hashlib.sha256(Path(problem).read_bytes()).hexdigest()
    test = build_kernelagent_test_from_path(
        problem, seed=config.random_seed, evaluation_protocol=config.evaluation_protocol,
        invocation_protocol=config.invocation_protocol, num_correct_trials=config.num_correct_trials)
    state = start['initial_state']
    latency = state['initial_kernel_ms']
    if (original_input['problem_sha256'] != problem_sha
            or original_input['test_code'] != test
            or original_input['config']['random_seed'] != config.random_seed
            or original_input['config']['gpu_id'] != config.gpu_id
            or generation.get('protocol') != 'timed-all-v1' or not generation.get('success')
            or generation.get('status') != 'completed'
            or any(slot.get('candidate_origin') != 'model_generated' for slot in generation['slots'])
            or not ordinary.get('optimization_stage_completed')
            or ordinary.get('total_rounds') != config.optimization_rounds
            or ordinary.get('initial_kernel_sha256') != entry['initial_kernel']['sha256']
            or ordinary.get('best_kernel_sha256') != entry['ordinary_kernel']['sha256']
            or start['binding']['kernel_sha256'] != entry['ordinary_kernel']['sha256']
            or start['binding']['problem_sha256'] != problem_sha
            or start['binding']['test_sha256'] != digest(test)
            or paths['common_test'].read_text() != test
            or start['binding']['seed'] != config.random_seed
            or start['binding']['model'] != config.model
            or not math.isfinite(latency) or latency <= 0
            or not (state.get('profile') or {}).get('ncu_metrics')
            or (Path(ordinary['memory']['evidence_dir']) / 'optimization_attempts.jsonl').resolve()
                != paths['ordinary_attempts']):
        raise ValueError('Archived ordinary outcome is not bound to the current task and verification')
    return paths


def ordinary_history(ordinary):
    evidence_dir = (ordinary.get("memory") or {}).get("evidence_dir")
    attempts = [attempt for row in read_jsonl(Path(evidence_dir) / "optimization_attempts.jsonl")
                for attempt in row.get("attempts", [])] if evidence_dir else []
    if any(((a.get("memory_decision") or {}).get("exposure") or {}).get("delivered_source_ids")
           for a in attempts):
        raise ValueError("Ordinary optimizer history contains delivered cross-task experience")
    return attempts[-5:]


def compare_common_start(run_child, config, env, problem, task_id, incumbent, snapshot,
                         memory_path, optimization_command, artifact_dir, *, archived_start=None,
                         archived_control=None, replay=None):
    """Give two continuations the same verified ordinary kernel and diagnosis."""
    if config.common_start_trial_protocol and memory_path is None:
        raise ValueError('Literal trials require memory-on attempt collection even with an empty snapshot')
    folder = artifact_dir / "protected_continuation"
    folder.mkdir()
    common_start = folder / "common_start.json"
    if archived_start is None:
        _extra_round(run_child, config, env, optimization_command, folder, "prepare", incumbent,
                     allow_invalid_start=False, common_start=common_start, prepare_common_start=True)
    else:
        common_start.write_bytes(archived_start.read_bytes())
    from kernel_memory.source_context import ADAPTATION_PROTOCOLS
    if config.common_start_reuse_path or config.memory_source_context_protocol in ADAPTATION_PROTOCOLS:
        ordinary = json.loads((artifact_dir / "optimization_result.json").read_text())
        start = json.loads(common_start.read_text())
        history = ordinary_history(ordinary)
        if start.get("ordinary_optimization_attempts") != history:
            start["ordinary_optimization_attempts"] = history
            _atomic_json(common_start, start)
    common_sha = hashlib.sha256(common_start.read_bytes()).hexdigest()
    if replay is not None:
        if (replay['task_id'] != task_id or replay['seed'] != config.random_seed
                or replay['common_start_sha256'] != common_sha
                or replay['memory_version'] != (snapshot or {}).get('memory_version')):
            raise ValueError('Interrupted search is for a different task or memory snapshot')
    reused_control = None
    archived_branch = archived_control['decision']['branch_evidence'] if archived_control is not None else {}
    if (archived_control is not None and config.common_start_trial_protocol is None
            and archived_branch.get('search_rounds', 1) == config.common_start_extra_rounds
            and archived_branch.get('feedback_protocol', 'off') == config.common_start_feedback_protocol):
        control = archived_control['decision']
        candidate = _reuse_artifact(archived_control['finalist'])
        final = _reuse_artifact(archived_control['final_evaluation'])
        evidence = control['branch_evidence']
        endpoint = control['final_evaluation']
        if (evidence['common_start_sha256'] != common_sha
                or evidence['start_internal_ms'] != start['initial_state']['initial_kernel_ms']
                or digest(incumbent.read_text()) != control['ordinary_incumbent_sha256']
                or digest(candidate.read_text()) != control['finalist_sha256']
                or endpoint['path'] != str(final)
                or endpoint['sha256'] != archived_control['final_evaluation']['sha256']
                or endpoint['evaluation_status'] != 'passed' or endpoint['correct'] is not True
                or control['memory_application']['delivered_source_ids']):
            raise ValueError('Archived control does not match the exact shared start and verification')
        from .adapter import wrap_kernel_as_modelnew
        from .completion import completed_evaluation

        retained = candidate if control['adopted'] else incumbent
        saved_model = folder / "archived_control_model.py"
        saved_model.write_text(wrap_kernel_as_modelnew(
            problem.read_text(), retained.read_text(), invocation_protocol=config.invocation_protocol))
        if (endpoint['endpoint_sha256'] != digest(retained.read_text())
                or not completed_evaluation(json.loads(final.read_bytes()), config, problem, saved_model)):
            raise ValueError('Archived control final evaluation failed validation')
        reused_control = dict(control, archived_control_reused=True)
    condition = identity({"task_id": task_id, "common_start_sha256": common_sha})
    order = ["memory_on", "memory_off"]
    random.Random(config.random_seed + task_id).shuffle(order)
    auxiliary = config.common_start_aux_gpu_id

    def search(arm, gpu=None):
        arm_folder = folder / arm
        arm_folder.mkdir()
        if replay is not None:
            origin = replay['branches'][arm]
            if origin['gpu_id'] != (gpu if gpu is not None else config.gpu_id):
                raise ValueError('Interrupted search GPU placement changed')
            candidate = arm_folder / 'candidate.py'
            metadata = arm_folder / 'candidate_metadata.json'
            shutil.copyfile(_reuse_artifact(origin['candidate']), candidate)
            shutil.copyfile(_reuse_artifact(origin['metadata']), metadata)
            logs = arm_folder / 'candidate_logs'
            logs.mkdir()
            for filename, reference in origin['evidence'].items():
                if filename not in ('optimization_attempts.jsonl', 'optimization_retrievals.jsonl'):
                    raise ValueError('Unexpected interrupted-search evidence file')
                shutil.copyfile(_reuse_artifact(reference), logs / filename)
            detail = {'metadata': str(metadata), 'start_sha256': digest(incumbent.read_text()),
                      'replayed_from': origin['metadata']['path']}
            candidate, evidence = _completed_extra_round(
                candidate, json.loads(metadata.read_text()), detail, metadata, common_start, gpu, config.gpu_id,
                rounds=config.common_start_extra_rounds, feedback_protocol=config.common_start_feedback_protocol)
            return arm_folder, candidate, evidence
        candidate, evidence = _extra_round(
            run_child, config, env, optimization_command, arm_folder, "candidate", incumbent,
            allow_invalid_start=False, common_start=common_start,
            memory_path=memory_path if arm == "memory_on" else None,
            search_gpu=gpu, rounds=config.common_start_extra_rounds,
        )
        return arm_folder, candidate, evidence

    active = [arm for arm in order if arm != "memory_off" or reused_control is None]
    if auxiliary is None or replay is not None:
        placement = dict(zip(order, (config.gpu_id, auxiliary)))
        branches = {arm: search(arm, placement[arm]) for arm in active}
    else:
        from .campaign_budget import check_task_boundary, gpu_ownership_monitor
        aux_config = replace(config, experiment_name=config.experiment_name + '_aux',
                             gpu_id=auxiliary, common_start_aux_gpu_id=None)
        with gpu_ownership_monitor(aux_config, wait_for_admission=True) as waiting:
            check_task_boundary(config.campaign_stop_file, artifact_dir.parent.parent, task_id,
                                gpu_id=auxiliary, admission_wait=waiting)
            placement = dict(zip(order, (config.gpu_id, auxiliary)))
            with ThreadPoolExecutor(max_workers=len(active)) as workers:
                results = {arm: workers.submit(search, arm, placement[arm]) for arm in active}
                branches = {arm: future.result() for arm, future in results.items()}
    if config.common_start_trial_protocol:
        attempts = branches["memory_on"][0] / "candidate_logs" / "optimization_attempts.jsonl"
        if not read_jsonl(attempts):
            raise RuntimeError(f"Literal trial attempt evidence was not recorded: {attempts}")
    shared_null = None
    if any(candidate.read_bytes() != incumbent.read_bytes() for _, candidate, _ in branches.values()):
        null_path = folder / "null.json"
        null = _measure(run_child, config, env, problem, incumbent, incumbent, condition,
                        config.random_seed, null_path)
        if not null["semantic_passed"]:
            raise RuntimeError(f"Common-start timing null failed: {null_path}")
        shared_null = (null_path, null)
    scored = {"memory_off": reused_control} if reused_control is not None else {}
    for arm, (arm_folder, candidate, evidence) in branches.items():
        scored[arm] = _score_optimizer_continuation(
            run_child, config, env, problem, task_id, incumbent, candidate, evidence,
            snapshot if arm == "memory_on" else None, arm_folder, shared_null=shared_null,
        )
    decision = dict(scored["memory_on"], protocol=COMMON_START_OPTIMIZER_ADOPTION,
                    common_start_sha256=common_sha, common_start_path=str(common_start),
                    common_start_control=scored["memory_off"], branch_order=order)
    _atomic_json(folder / "decision.json", decision)
    return (branches["memory_on"][1] if decision["adopted"] else incumbent), decision


def compare_protected(run_child, config, env, problem, task_id, runtime, initial, exploration, snapshot,
                      artifact_dir, *, optimization_metadata, frozen_baseline=None):
    """Try executable candidates after ordinary optimization has finished."""
    folder = artifact_dir / "verified_rule_comparison"
    folder.mkdir()
    code, source = _select(config, problem, runtime, initial, snapshot)
    prior = frozen_baseline if isinstance(frozen_baseline, list) else [frozen_baseline] if frozen_baseline else []

    def rank(entry):
        return entry["audit"]["lower_speedup_bound"], entry["experience_id"]

    frozen_candidates = [_select(config, problem, runtime, initial, previous) for previous in prior]
    frozen_code, frozen_source = max((pair for pair in frozen_candidates if pair[1] is not None),
                                     key=lambda pair: rank(pair[1]), default=(None, None))
    if frozen_source is not None and (source is None or rank(frozen_source) >= rank(source)):
        code, source = frozen_code, frozen_source

    ordinary = exploration.read_text()
    proposals = {"control": frozen_code, "memory": code}
    paths = {}
    for arm, proposal in proposals.items():
        if proposal is not None and proposal != ordinary:
            paths[arm] = folder / f"{arm}.py"
            paths[arm].write_text(proposal)

    seed = config.random_seed
    prior_versions = [previous["memory_version"] for previous in prior]
    binding = identity({
        "protocol": PROTECTED_RULE_ADOPTION, "task": task_id, "problem": digest(problem.read_text()),
        "snapshots": [*prior_versions, snapshot["memory_version"]],
        "incumbent": digest(ordinary),
    })
    noise = threshold = None
    if paths:
        null = _measure(run_child, config, env, problem, exploration, exploration, binding, seed,
                        folder / "null.json")
        if not null["semantic_passed"]:
            raise RuntimeError(f"Same-kernel timing null failed: {folder}")
        noise = max(abs(math.log(b / a)) for a, b in zip(null["parent_samples_ms"], null["candidate_samples_ms"]))
        threshold = adoption_threshold(noise)

    retained = dict.fromkeys(proposals, 1.0)
    results = {}
    measured = {}
    order = list(proposals)
    random.Random(seed + task_id).shuffle(order)
    for arm in order:
        proposal = proposals[arm]
        if arm not in paths:
            status = "incumbent" if arm == "control" and not prior else (
                "abstained" if proposal is None else "identical")
            results[arm] = {"status": status, "adopted": False}
            continue
        if proposal in measured:
            other = measured[proposal]
            retained[arm] = retained[other]
            results[arm] = dict(results[other], shared_with=other)
            continue
        measured[proposal] = arm
        ratios, measurements = [], []
        correct = True
        for offset in (1, 2):
            output = folder / f"{arm}_{offset}.json"
            result = _measure(run_child, config, env, problem, exploration, paths[arm], binding,
                              seed + offset, output)
            measurements.append(str(output))
            if not result["semantic_passed"]:
                correct = False
                break
            ratios.append(median(result["candidate_samples_ms"]) / median(result["parent_samples_ms"]))
        kept = correct and all(-math.log(ratio) >= threshold for ratio in ratios)
        if kept:
            retained[arm] = geometric_mean(ratios)
        results[arm] = {"status": "measured" if correct else "candidate_incorrect", "correct": correct,
                        "ratios": ratios, "measurements": measurements, "adopted": kept}

    result = {
        "protocol": PROTECTED_RULE_ADOPTION, "task_id": task_id,
        "snapshot_version": snapshot["memory_version"], "ordinary_incumbent_sha256": digest(ordinary),
        "source_task_id": source["task_id"] if source else None,
        "experience_id": source["experience_id"] if source else None,
        "source_profile": source["source_profile"] if source else None,
        "target_profile": initial_profile(optimization_metadata, initial),
        "noise_log_bound": noise, "adoption_log_threshold": threshold,
        "arms": results, "retained_ratios": retained, "memory_adopted": results["memory"]["adopted"],
        "memory_reduction_vs_control": 1 - retained["memory"] / retained["control"],
    }
    if prior:
        result.update(control_source_task_id=frozen_source["task_id"] if frozen_source else None,
                      control_experience_id=frozen_source["experience_id"] if frozen_source else None,
                      frozen_baseline_versions=prior_versions,
                      updated_snapshot_versions=[*prior_versions, snapshot["memory_version"]],
                      identical_candidate=code == frozen_code)
        if len(prior_versions) == 1:
            result["frozen_baseline_version"] = prior_versions[0]
    _atomic_json(folder / "decision.json", result)
    return (paths["memory"] if result["memory_adopted"] else exploration), result


def compare(run_child, config, env, problem, task_id, runtime, initial, exploration, snapshot,
            optimization_command, artifact_dir, *, optimization_metadata, frozen_baseline=None):
    """Dispatch the frozen comparison protocol for the held-out task."""
    if config.memory_verified_adoption_protocol == PROTECTED_RULE_ADOPTION:
        return compare_protected(
            run_child, config, env, problem, task_id, runtime, initial, exploration, snapshot,
            artifact_dir, optimization_metadata=optimization_metadata, frozen_baseline=frozen_baseline,
        )
    folder = artifact_dir / "verified_rule_comparison"
    folder.mkdir()
    profile = initial_profile(optimization_metadata, initial)
    patched = source = frozen_code = frozen_source = None
    if profile is not None:
        patched, source = _select(config, problem, runtime, initial, snapshot, target_profile=profile)
        if frozen_baseline is not None:
            frozen_code, frozen_source = _select(
                config, problem, runtime, initial, frozen_baseline, target_profile=profile,
            )
            def rank(entry):
                return entry["audit"]["lower_speedup_bound"], entry["experience_id"]
            if frozen_source is not None and (source is None or rank(frozen_source) >= rank(source)):
                patched, source = frozen_code, frozen_source
    starts = {"control": exploration}
    if frozen_baseline is not None:
        starts["memory"] = exploration
    for arm, code in (("control", frozen_code), ("memory", patched)):
        if code is not None:
            starts[arm] = folder / f"{arm}_start.py"
            starts[arm].write_text(code)
    identical_start = frozen_baseline is not None and starts["control"].read_bytes() == starts["memory"].read_bytes()

    seed = config.random_seed
    order = ["control"] if identical_start else list(starts)
    random.Random(seed + task_id).shuffle(order)
    candidates = {}
    branch_evidence = {}
    results = {}
    for arm in order:
        candidate, detail = _extra_round(
            run_child, config, env, optimization_command, folder, arm, starts[arm],
            allow_invalid_start=(frozen_source if arm == "control" else source) is not None,
        )
        branch_evidence[arm] = detail
        if candidate is None:
            results[arm] = {"correct": False, "status": detail["status"]}
        else:
            candidates[arm] = candidate
    binding = identity({"snapshot": snapshot["memory_version"], "task": task_id})
    null = _measure(run_child, config, env, problem, exploration, exploration, binding, seed,
                    folder / "null.json")
    if not null["semantic_passed"]:
        raise RuntimeError(f"Same-kernel timing null failed: {folder}")
    noise = max(abs(math.log(b / a)) for a, b in zip(null["parent_samples_ms"], null["candidate_samples_ms"]))
    threshold = adoption_threshold(noise)
    retained = dict.fromkeys(("memory", "control"), 1.0)
    for arm in candidates:
        output = folder / f"{arm}.json"
        data = _measure(run_child, config, env, problem, exploration, candidates[arm], binding, seed, output)
        row = {"correct": data["semantic_passed"], "measurement": str(output)}
        if row["correct"]:
            ratio = median(data["candidate_samples_ms"]) / median(data["parent_samples_ms"])
            kept = -math.log(ratio) >= threshold
            row.update(ratio=ratio, adopted=kept)
            if kept:
                retained[arm] = ratio
        results[arm] = row
    if identical_start:
        results["memory"] = dict(results["control"])
        branch_evidence["memory"] = dict(branch_evidence["control"], shared_with="control")
        retained["memory"] = retained["control"]
        if "control" in candidates:
            candidates["memory"] = candidates["control"]
    result = {
        "task_id": task_id, "snapshot_version": snapshot["memory_version"],
        "source_task_id": source["task_id"] if source else None,
        "experience_id": source["experience_id"] if source else None,
        "source_profile": source["source_profile"] if source else None,
        "target_profile": profile,
        "noise_log_bound": noise, "adoption_log_threshold": threshold,
        "retained_ratios": retained, "memory_reduction_vs_control": 1 - retained["memory"] / retained["control"],
        "arms": results, "branch_evidence": branch_evidence, "memory_adopted": retained["memory"] < 1,
    }
    if frozen_baseline is not None:
        result.update(
            control_source_task_id=frozen_source["task_id"] if frozen_source else None,
            control_experience_id=frozen_source["experience_id"] if frozen_source else None,
            frozen_baseline_version=frozen_baseline["memory_version"],
            updated_snapshot_versions=[frozen_baseline["memory_version"], snapshot["memory_version"]],
            identical_start=identical_start,
        )
    _atomic_json(folder / "decision.json", result)
    return (candidates["memory"] if result["memory_adopted"] else exploration), result
