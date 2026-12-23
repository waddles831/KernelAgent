# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Profiles Triton kernels using NVIDIA Nsight Compute (NCU)."""

import json
import copy
import hashlib
import os
import logging
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from kernel_perf_agent.kernel_opt.profiler.ncu_profiler import (
    load_ncu_metrics,
    metrics_to_prompt,
    profile_triton_kernel,
)
from triton_kernel_agent.opt_worker_component.profiling.ncu_wrapper_factory import (
    NCUWrapperFactory,
)

# Default timeout for NCU profiling in seconds
DEFAULT_NCU_TIMEOUT_SECONDS = 300

# Default timeout for waiting on profiling semaphore (15 minutes)
# If exceeded, profiling is skipped for this round to prevent deadlocks
DEFAULT_SEMAPHORE_TIMEOUT_SECONDS = 900


@dataclass
class ProfilerMetadata:
    """Metadata about a profiling run."""

    kernel_file: str
    problem_file: str
    round_num: int
    timestamp: str
    ncu_version: str | None
    cache_key: str | None = None
    reused_from: dict[str, Any] | None = None
    owned_process: dict[str, Any] | None = None


@dataclass
class ProfilerResults:
    """
    Results from a kernel profiling run.

    This dataclass encapsulates both the metrics DataFrame and the parsed
    metrics dictionary, along with metadata about the profiling run.
    """

    metrics_df: pd.DataFrame
    metrics: Dict[str, Any]
    metadata: ProfilerMetadata

    def to_dict(self) -> Dict[str, Any]:
        """Convert results to a dictionary for JSON serialization."""
        return {
            "metrics": self.metrics,
            "metadata": asdict(self.metadata),
        }

    def to_json(self) -> str:
        """Convert results to a JSON string."""
        return json.dumps(self.to_dict(), indent=2)


class KernelProfiler:
    def __init__(
        self,
        logger: logging.Logger,
        artifacts_dir: Path,
        logs_dir: Path,
        ncu_bin_path: str | None = None,
        ncu_timeout_seconds: int = DEFAULT_NCU_TIMEOUT_SECONDS,
        profiling_semaphore: Any | None = None,
    ):
        """
        Initialize the kernel profiler.

        Args:
            logger: Logger instance
            artifacts_dir: Directory for optimization artifacts
            logs_dir: Directory for saving profiling logs
            ncu_bin_path: Path to NCU binary (auto-detect if None)
            ncu_timeout_seconds: Timeout for NCU profiling in seconds
            profiling_semaphore: Semaphore to limit concurrent NCU profiling.
                NCU requires exclusive GPU access, so this should typically be
                set to 1 to serialize profiling across all workers.
        """
        self.logger = logger
        self.artifacts_dir = artifacts_dir
        self.logs_dir = logs_dir
        self.ncu_bin_path = ncu_bin_path
        self.ncu_timeout_seconds = (
            float(os.environ['KERNELAGENT_OPTIMIZATION_PROFILE_TIMEOUT_S'])
            if 'KERNELAGENT_OPTIMIZATION_PROFILE_TIMEOUT_S' in os.environ else
            float(os.environ.get('KERNELAGENT_TEST_TIMEOUT_S', ncu_timeout_seconds))
            if ncu_timeout_seconds == DEFAULT_NCU_TIMEOUT_SECONDS else ncu_timeout_seconds
        )
        self.profiling_semaphore = profiling_semaphore
        self.wrapper_factory = NCUWrapperFactory(logger)
        # Instance-local only: never reuse measurements across tasks, processes,
        # GPUs or experiment arms. Failed profiles are never cached.
        self._profile_cache: dict[str, ProfilerResults] = {}

    @cached_property
    def ncu_version(self) -> str | None:
        """
        NCU version string (cached).

        Returns:
            Version string like "2025.2.1.0" or None if unavailable
        """
        try:
            ncu_cmd = self.ncu_bin_path or "ncu"
            result = subprocess.run(
                [ncu_cmd, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                # Extract version from output
                # Example: "Version 2025.2.1.0 (build 35987062) (public-release)"
                for line in result.stdout.strip().split("\n"):
                    if line.startswith("Version "):
                        return line.split()[1]
                return None
            return None
        except Exception as e:
            self.logger.debug(f"Failed to get NCU version: {e}")
            return None

    def _wait_with_backoff(self, attempt: int) -> None:
        """
        Wait with exponential backoff before retrying.

        Args:
            attempt: Current attempt number (1-indexed)
        """
        wait_time = 2**attempt  # Exponential backoff: 2, 4, 8 seconds
        self.logger.warning(f"Retrying in {wait_time}s...")
        time.sleep(wait_time)

    def _cache_key(self, kernel_file: Path, problem_file: Path) -> str:
        context = {
            "version": "instance-exact-profile-v1",
            "kernel_sha256": hashlib.sha256(kernel_file.read_bytes()).hexdigest(),
            "problem_sha256": hashlib.sha256(problem_file.read_bytes()).hexdigest(),
            "problem_path": str(problem_file.resolve()),
            "template_sha256": hashlib.sha256(self.wrapper_factory.WRAPPER_TEMPLATE.read_bytes()).hexdigest(),
            "ncu_bin": self.ncu_bin_path,
            "ncu_version": self.ncu_version,
            "timeout": self.ncu_timeout_seconds,
            "launch_skip": 0 if os.environ.get("KERNELAGENT_PROFILE_PROTOCOL")=="launch-attribution-v1" else 3, "launch_count": None if os.environ.get("KERNELAGENT_PROFILE_PROTOCOL")=="launch-attribution-v1" else 20,
            "environment": {k: v for k, v in os.environ.items()
                            if k.startswith(("KERNELAGENT_", "CUDA_", "NVIDIA_", "TRITON_"))},
        }
        # Only the hash is persisted; environment values may contain local paths.
        return hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()

    def profile_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int = 2,
    ) -> ProfilerResults | None:
        """
        Profile kernel with NCU (with retry logic).

        NCU profiling can fail due to GPU contention or transient issues.
        This method automatically retries with exponential backoff.

        If a profiling_semaphore was provided, this method will acquire it
        before profiling to limit concurrent NCU operations (NCU requires
        exclusive GPU access).

        Args:
            kernel_file: Path to kernel file
            problem_file: Path to problem file
            round_num: Current optimization round number (used for file naming
                and tracking which optimization iteration this profiling belongs to)
            max_retries: Maximum number of retry attempts (default: 2)

        Returns:
            ProfilerResults containing metrics and metadata, or None on failure

        Example:
            >>> profiler = KernelProfiler(logger, artifacts_dir, logs_dir)
            >>> results = profiler.profile_kernel(
            ...     Path("kernel.py"), Path("problem.py"), round_num=1
            ... )
            >>> if results:
            ...     print(f"DRAM throughput: {results.metrics['dram__throughput']}")
        """
        lock_timeout=float(os.environ.get('KERNELAGENT_OPTIMIZATION_LOCK_TIMEOUT_S',DEFAULT_SEMAPHORE_TIMEOUT_SECONDS))
        self.logs_dir.mkdir(parents=True,exist_ok=True)
        (self.logs_dir/'profiling_timeout_contract.json').write_text(json.dumps({'ncu_timeout_s':self.ncu_timeout_seconds,'lock_wait_timeout_s':lock_timeout}))
        cache_key = self._cache_key(kernel_file, problem_file)
        cached = self._profile_cache.get(cache_key)
        if cached is not None:
            results = copy.deepcopy(cached)
            results.metadata = ProfilerMetadata(
                kernel_file=str(kernel_file), problem_file=str(problem_file),
                round_num=round_num, timestamp=datetime.utcnow().isoformat() + "Z",
                ncu_version=self.ncu_version, cache_key=cache_key,
                reused_from=asdict(cached.metadata),
                owned_process=cached.metadata.owned_process,
            )
            self._save_profiler_results(results)
            self.logger.info(f"[Round {round_num}] Reusing exact successful NCU profile {cache_key[:12]} (no NCU launch)")
            return results

        # Create NCU wrapper script
        wrapper_file = self.wrapper_factory.create_ncu_wrapper(
            kernel_file, problem_file, self.artifacts_dir
        )

        # Acquire profiling semaphore if available (NCU requires exclusive GPU access)
        semaphore_acquired = False
        if self.profiling_semaphore is not None:
            self.logger.info(f"[Round {round_num}] Waiting for profiling semaphore...")
            # Use timeout to prevent deadlock if another worker was killed while holding semaphore
            semaphore_acquired = self.profiling_semaphore.acquire(
                timeout=lock_timeout
            )
            if not semaphore_acquired:
                self.logger.warning(
                    f"[Round {round_num}] Semaphore timeout after {lock_timeout}s, "
                    "skipping profiling for this round"
                )
                return None
            self.logger.info(f"[Round {round_num}] Acquired profiling semaphore")

        try:
            from kernelbench_runner.generation_control import from_environment
            control = from_environment()
            if control is None:
                results = self._profile_kernel_impl(
                    wrapper_file, kernel_file, problem_file, round_num, max_retries
                )
            else:
                # Keep the lease outside the legacy retry/fallback handlers.
                # A failed original profile is an exhausted action, never a
                # second NCU draw or an apparently valid partial worker result.
                import uuid
                evidence = self.logs_dir / f'controlled_profile_{uuid.uuid4().hex}.json'
                with control.action('optimization_profile', evidence) as reservation:
                    reservation['process_timeout_s'] = self.ncu_timeout_seconds
                    reservation['cleanup_reservation_s'] = 5
                    available = reservation['wall_reservation_s'] - (control.now() - reservation['started_monotonic'])
                    if not 0 < self.ncu_timeout_seconds + 5 < available:
                        raise ValueError('NCU timeout does not fit reserved wall time')
                    reservation['kernel_sha256'] = hashlib.sha256(kernel_file.read_bytes()).hexdigest()
                    reservation['problem_sha256'] = hashlib.sha256(problem_file.read_bytes()).hexdigest()
                    try:
                        results = self._profile_kernel_impl(
                            wrapper_file, kernel_file, problem_file, round_num, 1
                        )
                    except BaseException as exc:
                        if hasattr(exc, 'owned_process'):
                            reservation['owned_process'] = exc.owned_process
                        raise
                    if results is None or not results.metrics:
                        raise RuntimeError('Bounded optimization profile failed; no retry/fallback')
                    results.metadata.cache_key = cache_key
                    from utils.owned_subprocess import verify as verify_ownership
                    verify_ownership(results.metadata.owned_process, returncode=0)
                    self._save_profiler_results(results)
                    from kernelbench_runner.timed_generation import save
                    save(evidence, results.to_dict())
                    reservation['profile_evidence_sha256'] = hashlib.sha256(evidence.read_bytes()).hexdigest()
            if results is not None and results.metrics:
                results.metadata.cache_key = cache_key
                self._save_profiler_results(results)
                self._profile_cache[cache_key] = copy.deepcopy(results)
            return results
        finally:
            if semaphore_acquired:
                self.profiling_semaphore.release()
                self.logger.debug(f"[Round {round_num}] Released profiling semaphore")

    def _profile_kernel_impl(
        self,
        wrapper_file: Path,
        kernel_file: Path,
        problem_file: Path,
        round_num: int,
        max_retries: int,
    ) -> ProfilerResults | None:
        """Internal implementation of profile_kernel (called with semaphore held)."""
        from kernelbench_runner.optimization_process import control
        bounded = control() is not None
        for attempt in range(1, max_retries + 1):
            try:
                self.logger.info(
                    f"[Round {round_num}] NCU profiling attempt {attempt}/{max_retries}..."
                )

                # Profile with NCU
                csv_file = f"ncu_round_{round_num}.csv"
                if bounded:
                    import uuid
                    csv_file = f'ncu_round_{round_num}_{uuid.uuid4().hex}.csv'
                attributed = os.environ.get('KERNELAGENT_PROFILE_PROTOCOL') == 'launch-attribution-v1'
                capture_file = wrapper_file.with_suffix('.capture.json')
                capture_file.unlink(missing_ok=True)
                csv_path = profile_triton_kernel(
                    benchmark_script=wrapper_file,
                    workdir=self.artifacts_dir,
                    out_csv=csv_file,
                    ncu_bin=self.ncu_bin_path,
                    launch_skip=0 if attributed else 3,
                    launch_count=0 if attributed else 20,
                    capture_range=attributed,
                    timeout=self.ncu_timeout_seconds,
                )

                # Load and parse metrics
                if attributed:
                    from kernel_memory.profile_attribution import load_launches, attribute
                    metrics_df = load_launches(csv_path)
                    complete = capture_file.exists() and json.loads(capture_file.read_text()).get('capture_complete') is True
                    metrics = attribute(metrics_df, capture_complete=complete)
                else:
                    metrics_df = load_ncu_metrics(csv_path, select="last")
                    metrics = json.loads(metrics_to_prompt(metrics_df))

                # Build ProfilerResults
                from kernelbench_runner.optimization_process import control
                ownership = None
                if control() is not None:
                    ownership = json.loads(csv_path.with_suffix('.owned_index.json').read_text())
                results = ProfilerResults(
                    metrics_df=metrics_df,
                    metrics=metrics,
                    metadata=ProfilerMetadata(
                        kernel_file=str(kernel_file),
                        problem_file=str(problem_file),
                        round_num=round_num,
                        timestamp=datetime.utcnow().isoformat() + "Z",
                        ncu_version=self.ncu_version,
                        owned_process=ownership,
                    ),
                )

                # Save metrics with metadata
                self._save_profiler_results(results)

                self.logger.info(f"✅ NCU profiling completed for round {round_num}")
                return results

            except FileNotFoundError as e:
                if bounded:
                    raise
                self.logger.error(f"❌ File not found during profiling: {e}")
                return None

            except subprocess.TimeoutExpired:
                if bounded:
                    raise
                is_final_attempt = attempt >= max_retries
                if is_final_attempt:
                    self.logger.error(
                        f"❌ NCU profiling timed out after {self.ncu_timeout_seconds}s "
                        f"(final attempt {attempt}/{max_retries})"
                    )
                    return None
                else:
                    self.logger.debug(
                        f"NCU profiling timed out after {self.ncu_timeout_seconds}s "
                        f"(attempt {attempt}/{max_retries})"
                    )
                    self._wait_with_backoff(attempt)
                    continue

            except json.JSONDecodeError as e:
                if bounded:
                    raise
                is_final_attempt = attempt >= max_retries
                if is_final_attempt:
                    self.logger.error(
                        f"❌ Failed to parse NCU metrics (final attempt): {e}"
                    )
                    return None
                else:
                    self.logger.debug(
                        f"Failed to parse NCU metrics (attempt {attempt}/{max_retries}): {e}"
                    )
                    self._wait_with_backoff(attempt)
                    continue

            except Exception as e:
                if bounded:
                    raise
                is_final_attempt = attempt >= max_retries
                if is_final_attempt:
                    self.logger.error(
                        f"❌ Unexpected error during profiling (final attempt): {e}",
                        exc_info=True,
                    )
                    return None
                else:
                    self.logger.debug(
                        f"Unexpected error during profiling (attempt {attempt}/{max_retries}): {e}"
                    )
                    self._wait_with_backoff(attempt)
                    continue

        # All retries exhausted
        self.logger.error(
            f"❌ NCU profiling failed after {max_retries} attempts for round {round_num}"
        )
        return None

    def _save_profiler_results(self, results: ProfilerResults) -> None:
        """
        Save profiling results with metadata to a JSON file.

        Args:
            results: ProfilerResults to save
        """
        metrics_file = (
            self.logs_dir / f"round{results.metadata.round_num:03d}_ncu_metrics.json"
        )

        with open(metrics_file, "w") as f:
            f.write(results.to_json())

        self.logger.debug(f"Saved metrics with metadata: {metrics_file}")
