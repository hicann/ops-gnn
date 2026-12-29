# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of CSRIsNonZero on the arch35 build (950, dav-3510).

The batch public call is timed for hit and miss cases, and the scalar public call
is timed separately (it returns a host boolean and therefore includes the
device-to-host synchronization). The profiler is intentionally independent of
dgl; DGL's Ascend CSRIsNonZero is validated on dav-2201 only.
"""

import argparse
import logging
import math
import os
import time
from functools import partial
from typing import NamedTuple

import ops_gnn
import torch


class Shape(NamedTuple):
    queries: int
    rows: int
    degree: int


SHAPES = (
    Shape(10_000, 1_000, 16),
    Shape(1_000, 100, 64),
    Shape(100, 10, 1_024),
    Shape(100_000, 10_000, 8),
    Shape(1, 1, 65_536),
)
DTYPES = {"int32": torch.int32, "int64": torch.int64}


def setup_device(name):
    device = torch.device(name)
    if device.type != "npu":
        return device
    index = device.index if device.index is not None else int(os.getenv("NPU_DEVICE_ID", "0"))
    torch.npu.set_device(index)
    return torch.device(f"npu:{index}")


def synchronize(device):
    if device.type == "npu":
        torch.npu.synchronize()


def make_csr(shape, dtype, device):
    row_ids = torch.arange(shape.rows, dtype=torch.int64, device=device)
    offsets = torch.arange(shape.degree, dtype=torch.int64, device=device) * shape.rows
    indices = (row_ids.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
    indptr = torch.arange(shape.rows + 1, dtype=torch.int64, device=device) * shape.degree
    return indptr.to(dtype), indices.to(dtype)


def make_queries(shape, dtype, device, miss):
    rows = torch.arange(shape.queries, dtype=torch.int64, device=device) % shape.rows
    if miss:
        if shape.rows == 1:
            cols = torch.full_like(rows, shape.rows * shape.degree)
        else:
            cols = (rows + 1) % shape.rows
    else:
        offsets = torch.arange(shape.queries, dtype=torch.int64, device=device) % shape.degree
        cols = rows + offsets * shape.rows
    return rows.to(dtype), cols.to(dtype)


def duration_ms(call, warmup, iterations, device):
    for _ in range(warmup):
        call()
    synchronize(device)
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        call()
        synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    median = samples[len(samples) // 2]
    p90 = samples[min(len(samples) - 1, math.ceil(0.9 * len(samples)) - 1)]
    return median, p90


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iter", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--dtype", default="int64", choices=tuple(DTYPES))
    parser.add_argument("--shape-index", type=int, default=None, choices=range(len(SHAPES)))
    args = parser.parse_args()
    if args.iter <= 0 or args.warmup < 0:
        parser.error("--iter must be positive and --warmup must be nonnegative")
    device = setup_device(args.device)
    if device.type != "npu":
        parser.error("benchmark_csr_is_nonzero requires an Ascend NPU")
    return args, device


def run_shape(shape, dtype, device, args):
    indptr, indices = make_csr(shape, dtype, device)
    num_cols = shape.rows * shape.degree
    for variant in ("hit", "miss"):
        rows, cols = make_queries(shape, dtype, device, miss=variant == "miss")
        call = partial(ops_gnn.csr_is_nonzero, indptr, indices, rows, cols)
        median, p90 = duration_ms(call, args.warmup, args.iter, device)
        logging.info(
            "mode=batch shape=%s variant=%s dtype=%s median_ms=%.3f p90_ms=%.3f",
            tuple(shape),
            variant,
            args.dtype,
            median,
            p90,
        )
    scalar = partial(ops_gnn.csr_is_nonzero_scalar, indptr, indices, 0, 0, num_cols)
    median, p90 = duration_ms(scalar, args.warmup, args.iter, device)
    logging.info(
        "mode=scalar shape=%s variant=hit dtype=%s median_ms=%.3f p90_ms=%.3f",
        tuple(shape),
        args.dtype,
        median,
        p90,
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args, device = parse_args()
    dtype = DTYPES[args.dtype]
    logging.info("device=%s dtype=%s iter=%d warmup=%d",
                 torch.npu.get_device_name(device.index), args.dtype, args.iter, args.warmup)
    selected = range(len(SHAPES)) if args.shape_index is None else (args.shape_index,)
    for index in selected:
        logging.info("shape_index=%d", index)
        run_shape(SHAPES[index], dtype, device, args)


if __name__ == "__main__":
    main()
