# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared timing, logging, and CLI helpers for NPU benchmark scripts."""

import json
import logging
import statistics
import time

import torch


def configure_benchmark_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def add_common_bench_args(parser, default_iter=50, default_warmup=10, default_seed=2026):
    parser.add_argument("--iter", type=int, default=default_iter)
    parser.add_argument("--warmup", type=int, default=default_warmup)
    parser.add_argument("--seed", type=int, default=default_seed)
    parser.add_argument("--output", default=None)
    return parser


def validate_bench_args(parser, args):
    if args.iter <= 0 or args.warmup < 0:
        parser.error("iter must be positive and warmup must be nonnegative")
    return args


def measure_npu_samples(call, warmup: int, iters: int):
    last_out = None
    for _ in range(warmup):
        last_out = call()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        begin = time.perf_counter()
        last_out = call()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - begin) * 1e3)
    return samples, last_out


def summarize_samples(samples, digits: int = 4):
    ordered = sorted(samples)
    p95_idx = max(0, int(0.95 * len(ordered)) - 1)
    return round(statistics.median(samples), digits), round(ordered[p95_idx], digits)


def measure_avg_ms(call, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        call()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def emit_row(row, ensure_ascii: bool = True) -> None:
    logging.info("%s", json.dumps(row, ensure_ascii=ensure_ascii))


def write_jsonl_rows(output_path, rows) -> None:
    if not output_path:
        return
    with open(output_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def run_pointcloud_sweep(args, n_values, pointset_fn):
    configure_benchmark_logging()
    torch.npu.set_device(0)
    torch.manual_seed(args.seed)
    rows = []
    for dtype_name in args.dtype:
        dtype = getattr(torch, dtype_name)
        for dims in args.dims:
            for n in n_values:
                rows.extend(pointset_fn(dtype_name, dtype, dims, n, args))
    write_jsonl_rows(args.output, rows)
    return rows
