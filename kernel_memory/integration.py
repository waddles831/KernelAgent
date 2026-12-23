"""Integration helpers that glue the memory store to the run pipeline.

``MemoryBridge`` runs inside an optimization worker: it reads a frozen or live
store, retrieves bounded measured experience after the diagnosis is available,
and records what it retrieved.  It never writes to the store.

Everything here is inert when memory is disabled.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from kernel_memory.features import (
    compatibility_from_environment,
    extract_task_features,
)
from kernel_memory.retrieval import build_experience_context, retrieve_measured
from kernel_memory.schema import retrieval_record
from kernel_memory.store import MemoryConfig, MemoryStore


def make_memory_config(payload: dict[str, Any] | None) -> MemoryConfig | None:
    """Build a :class:`MemoryConfig` from a plain dict, or ``None`` for off."""
    if not payload:
        return None
    if str(payload.get("mode", "off")).strip().lower() == "off":
        return None
    config = MemoryConfig(
        protocol=payload.get("protocol", "v1"),
        namespace_id=payload.get('namespace_id'),
        retrieval_policy=payload.get("retrieval_policy","normal"), retrieval_seed=int(payload.get("retrieval_seed",42)),
        mode=payload.get("mode", "off"),
        store_dir=payload.get("store_dir") or payload.get("write_dir"),
        snapshot_dir=payload.get("snapshot_dir"),
        snapshot_label=payload.get("snapshot_label"),
        max_items=int(payload.get("max_items", 3)),
        prompt_budget_chars=int(payload.get("prompt_budget_chars", 4000)),
        include_failures=bool(payload.get("include_failures", True)),
        allow_foreign_compat=bool(payload.get("allow_foreign_compat", False)),
        record_generation_traces=bool(payload.get("record_generation_traces", False)),
        extra={'distillation_protocol': payload.get('distillation_protocol', 'off'),
               'hypothesis_delivery': payload.get('hypothesis_delivery', True),
               'semantic_selection_protocol': payload.get('semantic_selection_protocol', 'off')},
    )
    config.validate()
    return config


def build_compatibility(
    *,
    gpu_name: str | None,
    torch_version: str | None,
    triton_version: str | None,
    cuda_version: str | None = None,
    gpu_arch: list[str] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    return compatibility_from_environment(
        gpu_name=gpu_name,
        torch_version=torch_version,
        triton_version=triton_version,
        cuda_version=cuda_version,
        gpu_arch=gpu_arch,
        model=model,
    )


def detect_environment(model: str | None = None, gpu_arch: list[str] | None = None) -> dict[str, Any]:
    """Best-effort toolchain fingerprint; unknown fields stay ``None``."""
    gpu_name = torch_version = triton_version = cuda_version = None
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
    return build_compatibility(
        gpu_name=gpu_name,
        torch_version=torch_version,
        triton_version=triton_version,
        cuda_version=cuda_version,
        gpu_arch=gpu_arch,
        model=model,
    )


def task_context(problem_path: Path | str, *, task_id: int, task_name: str) -> dict[str, Any]:
    return {
        "task_id": int(task_id),
        "task_name": task_name,
        "task_features": extract_task_features(problem_path),
    }


class MemoryBridge:
    """Worker-side, read-only memory retrieval + retrieval logging."""

    def __init__(self, payload: dict[str, Any], *, logger: logging.Logger | None = None,allow_historical_read: bool = False):
        self.logger = logger or logging.getLogger(__name__)
        self.semantic_options = {key: payload.get(key) for key in (
            'semantic_model', 'semantic_api_base_url', 'semantic_api_key_env')}
        self.config = make_memory_config(payload)
        if self.config is None or not self.config.retrieval_enabled():
            self.enabled = False
            self.store = None
            self.memory_version = None
            self.snapshot_label = None
            self.retrieval_records: list[dict[str, Any]] = []
            return
        self.enabled = True
        if not allow_historical_read and (not self.config.namespace_id or self.config.is_frozen()):
            raise ValueError('Runtime retrieval requires its own online run namespace; historical views are audit-only')
        if not allow_historical_read:
            import os
            runtime_root=os.environ.get('KERNELAGENT_RUN_DIR')
            if not runtime_root or os.environ.get('KERNELAGENT_MEMORY_NAMESPACE_ID')!=self.config.namespace_id:
                raise ValueError('Memory configuration is not bound to this runtime namespace')
            if str(self.config.retrieval_dir())!=str(Path(runtime_root).resolve()/'memory'):
                raise ValueError('Runtime memory must be inside this run directory')
        self.store = MemoryStore(self.config.retrieval_dir(), read_only=True,namespace_id=self.config.namespace_id)
        if not allow_historical_read and payload.get('run_id')!=self.store.owner['origin_experiment_name']:
            raise ValueError('Memory owner differs from runtime arm')
        self.memory_version = self.store.memory_version()
        version_info = self.store.read_version_info()
        self.snapshot_label = version_info.get("snapshot_label") or payload.get("snapshot_label")
        self.compatibility = payload.get("compatibility") or {}
        self.task_features = payload.get("task_features") or {}
        self.task_id = int(payload.get("task_id", -1))
        self.task_name = payload.get("task_name", "")
        self.run_id = payload.get("run_id", "unknown")
        self.phase = payload.get("phase", "generation")
        self.static_rag_enabled = bool(payload.get("static_rag_enabled", False))
        self.retrieval_records = []

    def build_context(
        self,
        *,
        bottleneck_category: str,
        bottleneck_summary: str = "",
        performance_state: dict | None = None,
        round_num: int | None = None,
        worker_id: int | None = None,
        candidate_source: str = "",
    ) -> str:
        if not self.enabled or self.store is None:
            return ""
        if self.config.protocol=='quality-v5':
            from kernel_memory.experience_v5 import conditions
            self.task_features['experience_conditions']=conditions(self.task_features,performance_state,candidate_source)
        semantic = (self.config.extra.get('semantic_selection_protocol', 'off') != 'off'
                    and self.config.retrieval_policy == 'normal')
        items, stats = retrieve_measured(
            self.store,
            compatibility=self.compatibility,
            task_features=self.task_features,
            bottleneck_category=bottleneck_category,
            current_task_id=self.task_id,
            max_items=8 if semantic else self.config.max_items,
            include_failures=self.config.include_failures,
            allow_foreign_compat=self.config.allow_foreign_compat,
            phase=self.phase,
            performance_state=performance_state,
            retrieval_policy=self.config.retrieval_policy, retrieval_seed=self.config.retrieval_seed,
            query_nonce=f"{self.phase}:{round_num}:{worker_id}",
            semantic_pool=semantic,
        )
        if (self.config.extra.get('distillation_protocol', 'off') != 'off'
                and self.config.extra.get('hypothesis_delivery', True) and items):
            from kernel_memory.online_distillation import attach_hypotheses
            attach_hypotheses(self.store, items, self.task_id)
        if semantic and items:
            import os
            from kernel_memory.distillation import digest
            from kernel_memory.online_distillation import provider_call
            from kernel_memory.semantic_selection import packet_for, select, target_for
            target = target_for(self.task_features, task_id=self.task_id, phase=self.phase,
                                candidate_source=candidate_source,
                                metrics=(performance_state or {}).get('metrics', {}))
            target['compatibility'] = self.compatibility
            selection_protocol = self.config.extra['semantic_selection_protocol']
            packet = packet_for(items, target, namespace_id=self.config.namespace_id, task_id=self.task_id,
                                protocol=selection_protocol)
            run_root = self.store.directory.parent
            artifact = run_root / 'semantic_queries' / f'{self.task_id:03d}' / f'{self.phase}_{round_num}_{worker_id}_{digest(packet)[:16]}'
            chosen, decision = select(packet, provider_call(
                model=self.semantic_options['semantic_model'],
                api_key_env=self.semantic_options['semantic_api_key_env'],
                base_url=self.semantic_options['semantic_api_base_url'],
                events_path=run_root / 'llm_semantic_selection_events.jsonl',
                cache_dir=os.environ.get('KERNELAGENT_RESPONSE_CACHE_DIR'),
                phase='memory_selection_facts_v2' if selection_protocol in ('semantic-applicability-v2','semantic-applicability-v3') else 'memory_selection'),
                artifact, max_items=self.config.max_items)
            if decision['status'] == 'call_failed':
                raise RuntimeError('Semantic selection call failed; retained for inspection')
            by_id = {item['source_id']: item for item in items}
            items = [by_id[source_id] for source_id in chosen]
            proposals = {row['source_id']: row for row in decision['decisions']}
            for item in items:
                item['semantic_adaptation_proposal'] = proposals[item['source_id']]
            stats['semantic_selection'] = {'status': decision['status'],
                                          'input_sha256': decision['input_sha256'],
                                          'artifact': str(artifact), 'selected_ids': chosen}
        context = build_experience_context(
            items,
            memory_version=self.memory_version,
            frozen=self.config.is_frozen(),
            compatibility=self.compatibility,
            budget_chars=self.config.prompt_budget_chars,
        )
        if self.config.protocol in ("quality-v2", "quality-v3", "quality-v4", "quality-v5"):
            selected = [item for item in items if f"[source_id={item['source_id']}]" in context]
            stats["omitted_by_prompt_budget"] = len(items) - len(selected)
            items = selected
            for item in items:
                item['distilled_hypotheses'] = [
                    h for h in item.get('distilled_hypotheses', [])
                    if f"[hypothesis_id={h['hypothesis_id']}]" in context]
        record = retrieval_record(
            run_id=self.run_id,
            task_id=self.task_id,
            round_num=round_num,
            worker_id=worker_id,
            query={
                "bottleneck_category": bottleneck_category,
                "phase": self.phase,
                "performance_state": performance_state,
                "bottleneck_summary": bottleneck_summary[:400],
            },
            compatibility=self.compatibility,
            memory_mode=self.config.normalized_mode(),
            memory_version=self.memory_version,
            frozen=self.config.is_frozen(),
            snapshot_label=self.snapshot_label,
            static_rag_enabled=self.static_rag_enabled,
            retrieved=[
                {
                    "kind": item.get("kind"),
                    "source_id": item.get("source_id"),
                    "score": item.get("score"),
                    "compatibility_match": item.get("compatibility_match"),
                    "bottleneck_match": item.get("bottleneck_match"),
                    "action": item.get("action"),
                    "evidence_ids": item.get("evidence_ids"),
                    "state_match": item.get("state_match"),
                    "outcome": item.get("outcome"),
                    "source_state_id": (item.get("before_state") or {}).get("state_id"),
                    **({"experience": item.get("experience"),
                        "applicability": item.get("applicability"),
                        "verification_contract":item.get("verification_contract"),
                        "memory_namespace_id":item.get("memory_namespace_id"),
                        "verification_passed":item.get("verification_passed"),
                        "distilled_hypotheses":item.get('distilled_hypotheses', []),
                        "semantic_adaptation_proposal":item.get('semantic_adaptation_proposal')}
                       if self.config.protocol == "quality-v5" else {}),
                }
                for item in items
            ],
            prompt_block_chars=len(context),
        )
        if self.config.protocol in ("quality-v2", "quality-v3", "quality-v4", "quality-v5"):
            import hashlib
            record["memory_protocol"] = self.config.protocol
            record["prompt_context"] = context
            record["prompt_sha256"] = hashlib.sha256(context.encode()).hexdigest()
            record["query_task_features"] = self.task_features
        record["_retrieval_stats"] = stats
        if self.config.namespace_id:record['memory_namespace_id']=self.config.namespace_id
        self.retrieval_records.append(record)
        if items:
            self.logger.info(
                f"[memory] retrieved {len(items)} measured item(s) "
                f"(version={self.memory_version}, frozen={self.config.is_frozen()})"
            )
        return context

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "memory_namespace_id":self.config.namespace_id if self.config else None,
            "mode": self.config.normalized_mode() if self.config else "off",
            "memory_version": self.memory_version,
            "snapshot_label": self.snapshot_label,
            "retrieval_count": len(self.retrieval_records),
        }
