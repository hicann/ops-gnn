# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Timing harness shared by the experimental spline benchmarks.

The six benchmarks differ only in the inputs they build and the operator they
call, so the device selection, the warm-up, the synchronisation and the median
reduction live here once. An operator benchmark keeps a ``prepare`` function
that turns the parsed arguments into a zero-argument callable plus a label, and
``main`` does the rest.

The measured figure is the wall clock of one launch after ``warmup`` untimed
launches, median over ``iter`` samples, in milliseconds; every sample is
synchronised so the host launch overhead cannot hide behind the device queue.
"""

import argparse
import logging
import statistics
import time

import torch

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}

LOGGER = logging.getLogger("spline_benchmark")


def parse_args(op_name):
    """Command line shared by every benchmark, with the operator name in the help."""
    parser = argparse.ArgumentParser(description=f"Benchmark of experimental {op_name}")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dtype", default="float32", choices=list(DTYPES))
    parser.add_argument("--edges", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iter", type=int, default=50)
    return parser.parse_args()


def time_median(call, warmup, iterations):
    """Median launch time of ``call`` in milliseconds, after ``warmup`` launches."""
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        call()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def main(op_name, prepare):
    """Time one operator; ``prepare`` returns ``(callable, label)`` for the parsed arguments."""
    import torch_npu  # noqa: F401  # Register the NPU device.
    import ops_gnn.experimental

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(op_name)
    torch.npu.set_device(args.device)
    dtype = DTYPES[args.dtype]
    torch.manual_seed(0)
    call, label = prepare(ops_gnn, args, dtype, args.device)
    elapsed = time_median(call, args.warmup, args.iter)
    LOGGER.info("%s %s edges=%d %.4f ms (%s)", args.device, args.dtype, args.edges, elapsed, label)
