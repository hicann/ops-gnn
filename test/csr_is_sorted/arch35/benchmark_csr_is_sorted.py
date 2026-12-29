# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark ``csr_is_sorted`` on the arch35 build (950, dav-3510).

The operator returns a host ``bool``: every call reads the device verdict back
and synchronizes, so the whole public call is timed.

    NPU_DEVICE_ID=0 python test/csr_is_sorted/arch35/benchmark_csr_is_sorted.py
"""

import argparse
import logging
import os
import runpy
import time
from pathlib import Path
from typing import NamedTuple

import torch
import ops_gnn

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_is_sorted_reference"]
DTYPES = {"int32": torch.int32, "int64": torch.int64}


class Shape(NamedTuple):
    rows: int
    degree: int
    label: str


SHAPES = (
    Shape(1, 3000, "single-long-row"),
    Shape(2, 4096, "hot-row-edge-major"),
    Shape(65536, 4, "many-rows"),
    Shape(1 << 20, 2, "large-row-major"),
)


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


def _make_inputs(shape: Shape, dtype: torch.dtype, unsorted: bool):
    rows = shape.rows
    degrees = torch.full((rows,), shape.degree, dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(indptr[-1])
    starts = indptr[:-1]
    indices = torch.arange(nnz, dtype=torch.int64) - torch.repeat_interleave(starts, degrees)
    if unsorted:
        if shape.degree < 2:
            raise ValueError("an unsorted case needs a last-row degree of at least 2")
        indices[-1] = indices[-2] - 1
    return indptr.to(dtype), indices.to(dtype)


def _timeit(fn, pointer, columns, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn(pointer, columns)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn(pointer, columns)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def _verify():
    cases = (
        ([0, 3, 5, 5], [0, 1, 1, 2, 3], True),
        ([0, 3, 5, 5], [0, 2, 1, 2, 3], False),
        ([0], [], True),
    )
    for indptr, indices, expected in cases:
        pointer = torch.tensor(indptr, dtype=torch.int64, device=_device())
        columns = torch.tensor(indices, dtype=torch.int64, device=_device())
        got = ops_gnn.csr_is_sorted(pointer, columns)
        want = reference(torch.tensor(indptr, dtype=torch.int64),
                         torch.tensor(indices, dtype=torch.int64))
        if got != want or got != expected:
            raise AssertionError(f"reference check failed: got {got}, want {want}")
    logging.info("csr_is_sorted reference check passed on %s", torch.npu.get_device_name())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iter", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--dtype", default="int64", choices=tuple(DTYPES))
    args = parser.parse_args()
    if args.iter <= 0 or args.warmup < 0:
        parser.error("--iter must be positive and --warmup must be nonnegative")
    return args


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    torch.npu.set_device(_device())
    dtype = DTYPES[args.dtype]
    logging.info("device=%s dtype=%s iter=%d warmup=%d",
                 torch.npu.get_device_name(), args.dtype, args.iter, args.warmup)
    _verify()
    for shape in SHAPES:
        for unsorted in (False, True):
            indptr_cpu, indices_cpu = _make_inputs(shape, dtype, unsorted)
            pointer = indptr_cpu.to(_device())
            columns = indices_cpu.to(_device())
            latency = _timeit(ops_gnn.csr_is_sorted, pointer, columns, args.warmup, args.iter)
            logging.info("shape=%-20s rows=%8d nnz=%9d order=%-8s latency_ms=%8.3f",
                         shape.label, shape.rows, indices_cpu.numel(),
                         "unsorted" if unsorted else "sorted", latency)


if __name__ == "__main__":
    main()
