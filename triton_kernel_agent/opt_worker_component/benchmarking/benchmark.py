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

"""Unified benchmarking for Triton kernels and PyTorch baselines.

This module consolidates kernel and PyTorch benchmarking with improved timing
utilities, L2 cache clearing, and comprehensive statistics.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Optional

import torch
from utils.owned_subprocess import run as owned_reference_run

from triton_kernel_agent.opt_worker_component.searching.ptx_fingerprint import (
    ptx_hash_from_cache,
)

from triton_kernel_agent.opt_worker_component.benchmarking.timing import (
    compute_timing_stats,
    prepare_pytorch_model,
    time_with_cuda_events,
    time_with_triton_do_bench,
)


class BenchmarkLockManager:
    """Manages GPU benchmarking locks to prevent resource contention."""

    def __init__(self, lock: Any, worker_id: int, logger: logging.Logger):
        """Initialize the lock manager.

        Args:
            lock: Shared multiprocessing lock for serializing GPU access
            worker_id: Worker ID for logging
            logger: Logger instance
        """
        self.lock = lock
        self.worker_id = worker_id
        self.logger = logger

    def __enter__(self):
        """Acquire the benchmarking lock."""
        self.logger.info(f"⏳ Waiting for benchmark lock (worker {self.worker_id})...")
        timeout=os.environ.get('KERNELAGENT_OPTIMIZATION_LOCK_TIMEOUT_S')
        if timeout is None:
            self.lock.acquire()
        elif not self.lock.acquire(timeout=float(timeout)):
            raise TimeoutError(f'Benchmark GPU lock wait exceeded {timeout}s')
        self.logger.info(f"🔓 Acquired benchmark lock (worker {self.worker_id})")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Release the benchmarking lock."""
        try:
            self.lock.release()
            self.logger.info(f"🔒 Released benchmark lock (worker {self.worker_id})")
        except Exception as e:
            self.logger.warning(f"Failed to release benchmark lock: {e}")
        return False


class Benchmark:
    """Unified benchmark for Triton kernels and PyTorch baselines.

    Supports two modes:
    1. Subprocess mode: Runs benchmarks in isolated processes (for compatibility)
    2. Direct mode: Uses in-process timing utilities (faster, more flexible)
    """

    def __init__(
        self,
        logger: logging.Logger,
        artifacts_dir: Path,
        benchmark_lock: Any,
        worker_id: int = 0,
        warmup: int = 25,
        repeat: int = 100,
        timing_method: str = "cuda_event",
    ):
        """Initialize the benchmark.

        Args:
            logger: Logger instance
            artifacts_dir: Directory for benchmark artifacts
            benchmark_lock: Shared lock to serialize GPU benchmarking
            worker_id: Worker ID
            warmup: Number of warmup iterations (or warmup time in ms for do_bench)
            repeat: Number of repeat iterations (or rep time in ms for do_bench)
            timing_method: Timing method ("cuda_event", "do_bench", "host_time")
        """
        self.logger = logger
        self.artifacts_dir = artifacts_dir
        self.lock_manager = BenchmarkLockManager(benchmark_lock, worker_id, logger)
        # Runner-configured do_bench windows must match final evaluation.
        # Standalone callers without the runner environment retain defaults.
        window_names = ('KERNELAGENT_BENCHMARK_WARMUP_MS', 'KERNELAGENT_BENCHMARK_REP_MS')
        runner_windows = [os.environ.get(name) for name in window_names]
        if any(value is not None for value in runner_windows):
            if any(value is None for value in runner_windows):
                raise ValueError('Both runner benchmark millisecond windows are required')
            # Runner windows are durations, never CUDA-event iteration counts.
            # This also keeps reference timing consistent with candidate/final timing.
            self.warmup, self.repeat = map(float, runner_windows)
            timing_method = 'do_bench'
        else:
            self.warmup, self.repeat = warmup, repeat
        import math
        if not all(math.isfinite(value) and value > 0 for value in (self.warmup,self.repeat)):
            raise ValueError('Benchmark windows must be positive')
        if timing_method != 'do_bench':
            if any(int(value) != value for value in (self.warmup,self.repeat)):
                raise ValueError('Iteration-based benchmark counts must be integers')
            self.warmup, self.repeat = int(self.warmup), int(self.repeat)
        self.timing_method = timing_method

    def benchmark_kernel(
        self,
        kernel_file: Path,
        problem_file: Path,
        baseline_file: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Benchmark Triton kernel performance using subprocess isolation.

        Uses subprocess for crash protection of potentially buggy kernels.

        Args:
            kernel_file: Path to kernel file
            problem_file: Path to problem file
            baseline_file: Path to baseline kernel (optional)

        Returns:
            Dictionary with benchmark results:
                - time_ms: Mean time in ms
                - speedup: Speedup vs baseline
        """
        ptx_cache_dir = Path(tempfile.mkdtemp(prefix="triton_cache_bench_"))
        try:
            with self.lock_manager:
                results_json = self.artifacts_dir / "benchmark_results.json"
                # A failed child must never inherit a previous call's result.
                results_json.unlink(missing_ok=True)
                benchmark_script = Path(__file__).parent / "kernel_subprocess.py"

                # Use KERNEL_PROFILER_PYTHON (the PAR bootstrap) when set, like
                # ncu_profiler.py; bare sys.executable is un-bootstrapped in a PAR.
                bench_python = (
                    os.environ.get("KERNEL_PROFILER_PYTHON") or sys.executable
                )

                cmd = [
                    bench_python,
                    str(benchmark_script),
                    "--problem",
                    str(problem_file),
                    "--kernel",
                    str(kernel_file),
                    "--warmup",
                    str(self.warmup),
                    "--repeat",
                    str(self.repeat),
                    "--json",
                    str(results_json),
                    "--quiet",
                ]

                if baseline_file:
                    cmd.extend(["--baseline"])

                # Isolate this benchmark's Triton compilation cache so we can
                # capture its PTX for fingerprint-based dedup without being
                # contaminated by sibling workers' artifacts.
                env = {**os.environ, "TRITON_CACHE_DIR": str(ptx_cache_dir)}

                effective_timeout=float(os.environ.get('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S',os.environ.get('KERNELAGENT_TEST_TIMEOUT_S','300')))
                (self.artifacts_dir/'benchmark_timeout_contract.json').write_text(json.dumps({'timeout_s':effective_timeout,'source':'optimizer subprocess environment'}))
                from kernelbench_runner.optimization_process import run as controlled_run
                result = controlled_run(
                    subprocess.run,
                    cmd,
                    kind='optimization_benchmark', directory=self.artifacts_dir / 'controlled_processes',
                    owned_cleanup=True,
                    inputs=(kernel_file, problem_file), outputs=(results_json,),
                    capture_output=True,
                    text=True,
                    timeout=float(os.environ.get('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S',os.environ.get('KERNELAGENT_TEST_TIMEOUT_S', '300'))),
                    env=env,
                )

                if result.returncode != 0:
                    structured_error = None
                    if results_json.exists():
                        try:
                            structured_error = json.loads(results_json.read_text()).get('kernels', {}).get(kernel_file.stem, {}).get('error')
                        except (ValueError,OSError):
                            pass
                    error_msg = (
                        structured_error
                        or result.stdout.strip()
                        or result.stderr.strip()
                        or "Unknown error"
                    )
                    (self.artifacts_dir / f'{kernel_file.stem}_benchmark_failure.json').write_text(json.dumps({
                        'returncode':result.returncode,'error':error_msg,
                        'stdout':result.stdout,'stderr':result.stderr},indent=2))
                    self.logger.error(f"Kernel benchmark failed: {error_msg}")
                    return {"time_ms": float("inf"), "speedup": 0.0, "ptx_hash": None}

                with open(results_json, "r") as f:
                    results = json.load(f)

                kernel_name = kernel_file.stem
                kernel_results = results.get("kernels", {}).get(kernel_name, {})
                from kernelbench_runner.optimization_process import control
                if control() is not None:
                    import math
                    measured = kernel_results.get('time_ms')
                    if type(measured) not in (int, float) or not math.isfinite(measured) or measured <= 0:
                        raise ValueError('Bounded benchmark lacks a finite positive measurement')

                # Capture the PTX fingerprint from the isolated cache dir.
                # A None result is graceful — dedup treats it as a singleton.
                ptx_hash = ptx_hash_from_cache(ptx_cache_dir)

                return {
                    "time_ms": kernel_results.get("time_ms", float("inf")),
                    "speedup": kernel_results.get("speedup", 1.0),
                    "ptx_hash": ptx_hash,
                    "compiler_resources": kernel_results.get("compiler_resources"),
                }

        except Exception as e:
            from kernelbench_runner.optimization_process import control
            bounded = control()
            if bounded is not None:
                bounded.hold(str(e))
                raise
            self.logger.error(f"Kernel benchmark failed: {e}")
            return {"time_ms": float("inf"), "speedup": 0.0, "ptx_hash": None}
        finally:
            shutil.rmtree(ptx_cache_dir, ignore_errors=True)

    def _bounded_reference(self, problem_file, dtype, *, compiled):
        from kernelbench_runner.optimization_process import run, control
        from kernelbench_runner.generation_control import PATH_ENV, SHA_ENV
        import math
        import uuid
        bounded = control()
        output = self.artifacts_dir / f'reference_{uuid.uuid4().hex}.json'
        dtype_name = str(dtype).removeprefix('torch.') if dtype is not None else 'auto'
        command = [os.environ.get('KERNEL_PROFILER_PYTHON') or sys.executable,
                   '-m', 'kernelbench_runner.optimization_baseline', '--problem', str(problem_file.resolve()),
                   '--output', str(output.resolve()), '--dtype', dtype_name,
                   '--warmup', str(self.warmup), '--repeat', str(self.repeat),
                   '--seed', str(bounded.policy['random_seed']),
                   '--timing-method', self.timing_method]
        if compiled:
            command.append('--compiled')
        env = dict(os.environ)
        # The parent holds the only lease; the child cannot recursively reserve
        # the same action and runs only the existing direct reference routine.
        env.pop(PATH_ENV, None);env.pop(SHA_ENV, None)
        try:
            with self.lock_manager:
                result = run(owned_reference_run, command, kind='optimization_reference',
                    directory=self.artifacts_dir / 'controlled_processes', inputs=(problem_file,), outputs=(output,),
                    report_path=output.with_suffix('.process.json'), cleanup_reservation_s=5,
                    capture_output=True, text=True, env=env, cwd=str(Path(__file__).resolve().parents[3]),
                    timeout=float(os.environ.get('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S', '300')))
                if result.returncode != 0:
                    raise RuntimeError('Bounded reference child failed; raw process evidence retained')
                observation = json.loads(output.read_text())
                measured = observation.get('time_ms')
                if type(measured) not in (int, float) or not math.isfinite(measured) or measured <= 0:
                    raise ValueError('Bounded reference lacks a finite positive measurement')
                return observation
        except BaseException as exc:
            bounded.hold(str(exc))
            raise

    def benchmark_pytorch(
        self,
        problem_file: Path,
        dtype: Optional[torch.dtype] = None,
    ) -> dict[str, Any]:
        """Benchmark PyTorch baseline using direct in-process timing.

        Always uses direct mode (PyTorch is stable, doesn't need subprocess isolation).

        Args:
            problem_file: Path to problem file (must define Model class and get_inputs())
            dtype: Data type to use (default: auto-detect based on model parameters)

        Returns:
            Dictionary with benchmark results:
                - time_ms: Mean time in ms
                - stats: Full timing statistics (mean, std, min, max, all_times, etc.)
        """
        from kernelbench_runner.optimization_process import control
        if control() is not None:
            return self._bounded_reference(problem_file, dtype, compiled=False)
        model = inputs = None
        try:
            with self.lock_manager:
                model, inputs = prepare_pytorch_model(
                    problem_file=problem_file,
                    device="cuda",
                    dtype=dtype,
                )

                if self.timing_method == "do_bench":
                    times = time_with_triton_do_bench(
                        lambda: model(*inputs),
                        [],
                        warmup=self.warmup,
                        rep=self.repeat,
                        verbose=False,
                    )
                else:  # cuda_event
                    times = time_with_cuda_events(
                        lambda: model(*inputs),
                        [],
                        num_warmup=self.warmup,
                        num_trials=self.repeat,
                        clear_cache=True,
                        verbose=False,
                    )

                stats = compute_timing_stats(times)

                return {
                    "time_ms": stats["mean"],
                    "stats": stats,
                }

        except Exception as e:
            self.logger.error(f"PyTorch baseline benchmark failed: {e}")
            self.logger.error(traceback.format_exc())
            return {"time_ms": float("inf")}
        finally:
            from kernelbench_runner.fairness import enabled
            if enabled():
                model = inputs = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()

    def benchmark_pytorch_compile(
        self,
        problem_file: Path,
        dtype: Optional[torch.dtype] = None,
    ) -> dict[str, Any]:
        """Benchmark torch.compile'd PyTorch baseline using direct in-process timing.

        Mirrors benchmark_pytorch() but wraps the model with torch.compile()
        and uses extended warmup (3 forward calls) before timing to allow
        compilation and warm caches.

        Args:
            problem_file: Path to problem file (must define Model class and get_inputs())
            dtype: Data type to use (default: auto-detect based on model parameters)

        Returns:
            Dictionary with benchmark results:
                - time_ms: Mean time in ms
                - stats: Full timing statistics (mean, std, min, max, all_times, etc.)
        """
        from kernelbench_runner.optimization_process import control
        if control() is not None:
            return self._bounded_reference(problem_file, dtype, compiled=True)
        model = inputs = None
        try:
            with self.lock_manager:
                model, inputs = prepare_pytorch_model(
                    problem_file=problem_file,
                    device="cuda",
                    dtype=dtype,
                )

                model = torch.compile(model)

                # Extended warmup: 3 forward calls to trigger compilation
                for _ in range(3):
                    model(*inputs)
                torch.cuda.synchronize()

                if self.timing_method == "do_bench":
                    times = time_with_triton_do_bench(
                        lambda: model(*inputs),
                        [],
                        warmup=self.warmup,
                        rep=self.repeat,
                        verbose=False,
                    )
                else:  # cuda_event
                    times = time_with_cuda_events(
                        lambda: model(*inputs),
                        [],
                        num_warmup=self.warmup,
                        num_trials=self.repeat,
                        clear_cache=True,
                        verbose=False,
                    )

                stats = compute_timing_stats(times)

                return {
                    "time_ms": stats["mean"],
                    "stats": stats,
                }

        except Exception as e:
            self.logger.error(f"PyTorch compile benchmark failed: {e}")
            self.logger.error(traceback.format_exc())
            return {"time_ms": float("inf")}
        finally:
            from kernelbench_runner.fairness import enabled
            if enabled():
                model = inputs = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()
