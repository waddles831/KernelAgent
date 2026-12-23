"""Isolated reference timing child for bounded optimization only."""
import argparse
import logging
from pathlib import Path
import threading


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--problem', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compiled', action='store_true')
    parser.add_argument('--dtype', default='auto', choices=['auto', 'float16', 'float32', 'float64', 'bfloat16'])
    parser.add_argument('--warmup', type=float, required=True)
    parser.add_argument('--repeat', type=float, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--timing-method', required=True)
    args = parser.parse_args()
    from .generation_control import from_environment
    if from_environment() is not None:
        raise ValueError('Reference child must run inside the parent-owned GPU lease')
    import torch
    import random
    import numpy as np
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import Benchmark
    from .timed_generation import save
    benchmark = Benchmark(logging.getLogger('reference-child'), args.output.parent,
                          threading.Lock(), warmup=args.warmup, repeat=args.repeat,
                          timing_method=args.timing_method)
    function = benchmark.benchmark_pytorch_compile if args.compiled else benchmark.benchmark_pytorch
    result = function(args.problem, dtype=None if args.dtype == 'auto' else getattr(torch, args.dtype))
    save(args.output, result)


if __name__ == '__main__':
    main()
