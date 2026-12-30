# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reproducible A2/A3 fps benchmark over representative point-cloud shapes."""

import argparse
import importlib.util
import logging
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import ops_gnn


CASES = [
    (4096, 3, 0.25),
    (4096, 128, 0.25),
    (8192, 3, 0.25),
    (8192, 64, 0.25),
    (16384, 3, 0.125),
    (32000, 3, 0.125),
]


def _load_bench_utils():
    utils_path = Path(__file__).resolve().parents[2] / "common" / "benchmark_utils.py"
    spec = importlib.util.spec_from_file_location("_ops_gnn_benchmark_utils", utils_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bench_case(bench_utils, n: int, d: int, ratio: float, dtype: torch.dtype, warmup: int, iters: int) -> float:
    torch.manual_seed(2026)
    src = torch.randn(n, d, dtype=dtype, device="npu")
    return bench_utils.measure_avg_ms(lambda: ops_gnn.fps(src, ratio=ratio, random_start=False), warmup, iters)


def main() -> None:
    bench_utils = _load_bench_utils()
    bench_utils.configure_benchmark_logging()
    parser = argparse.ArgumentParser(description="Benchmark ops_gnn.fps on arch22")
    parser.add_argument("--dtype", default="float32", choices=["float16", "float32", "float64"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    logging.info("%16s %8s %10s %12s", "shape", "ratio", "dtype", "avg_ms")
    for n, d, ratio in CASES:
        ms = bench_case(bench_utils, n, d, ratio, dtype, args.warmup, args.iters)
        logging.info("%16s %8.3f %10s %12.4f", f"({n}, {d})", ratio, args.dtype, ms)


if __name__ == "__main__":
    main()
