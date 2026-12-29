# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark ``csr_to_simple`` on the arch35 build (950, dav-3510).

    NPU_DEVICE_ID=0 python test/csr_to_simple/arch35/benchmark_csr_to_simple.py
    NPU_DEVICE_ID=0 python test/csr_to_simple/arch35/benchmark_csr_to_simple.py --rows 262144 --avg-degree 8
"""

import argparse
import logging
import os
import runpy
import time
from pathlib import Path

import torch

from ops_gnn import csr_to_simple

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_to_simple_reference"]

LOGGER = logging.getLogger("csr_to_simple_benchmark")
DEVICE = torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")
WARMUP = 5
ITERS = 20


def _timeit(fn, *args, **kwargs):
    for _ in range(WARMUP):
        fn(*args, **kwargs)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(ITERS):
        fn(*args, **kwargs)
    torch.npu.synchronize()
    return (time.perf_counter() - start) / ITERS


def _check_outputs(got, want):
    names = ("out_indptr", "out_indices", "count", "edge_map")
    for name, value, expected in zip(names, got, want):
        if not torch.equal(value.cpu(), expected):
            raise AssertionError(f"{name}: reference check failed")


def _verify():
    pointer = torch.tensor([0, 3, 6], dtype=torch.int64)
    columns = torch.tensor([2, 0, 0, 1, 2, 1], dtype=torch.int64)
    values = torch.tensor([5, 0, 3, 1, 4, 2], dtype=torch.int64)
    for is_sorted in (True, False):
        for data in (None, values):
            want = reference(pointer, columns, data, is_sorted)
            got = csr_to_simple(
                pointer.to(DEVICE), columns.to(DEVICE),
                None if data is None else data.to(DEVICE), is_sorted)
            _check_outputs(got, want)
    LOGGER.info("csr_to_simple reference check passed on %s", torch.npu.get_device_name())


def _matrix(num_rows, avg_degree, num_cols, sorted_rows, seed=1):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 2 * avg_degree + 1, (num_rows,), generator=generator,
                            dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    edges = int(indptr[-1])
    columns = torch.randint(0, num_cols, (edges,), generator=generator, dtype=torch.int64)
    if sorted_rows:
        cursor = 0
        for degree in degrees.tolist():
            stop = cursor + degree
            columns[cursor:stop] = torch.sort(columns[cursor:stop]).values
            cursor = stop
    return indptr, columns


def _bench(label, indptr, columns, data, is_sorted):
    args = (indptr, columns, data, is_sorted)
    seconds = _timeit(csr_to_simple, *args)
    LOGGER.info("csr_to_simple %s rows=%s nnz=%s data=%s is_sorted=%s %.3f ms",
                label, indptr.numel() - 1, columns.numel(),
                "yes" if data is not None else "no", is_sorted, seconds * 1e3)


def _parse_args():
    parser = argparse.ArgumentParser(description="Benchmark csr_to_simple on Ascend 950")
    parser.add_argument("--rows", type=int, default=1 << 16)
    parser.add_argument("--avg-degree", type=int, default=8)
    parser.add_argument("--num-cols", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main():
    args = _parse_args()
    if not torch.npu.is_available():
        raise SystemExit("benchmark_csr_to_simple requires an Ascend NPU")
    torch.npu.set_device(DEVICE)
    _verify()

    sorted_indptr, sorted_columns = _matrix(
        args.rows, args.avg_degree, args.num_cols, True, args.seed)
    unsorted_indptr, unsorted_columns = _matrix(
        args.rows, args.avg_degree, args.num_cols, False, args.seed)
    edges = sorted_columns.numel()
    generator = torch.Generator().manual_seed(args.seed + 1)
    data = torch.randperm(edges, generator=generator, dtype=torch.int64).to(DEVICE)

    sorted_indptr = sorted_indptr.to(DEVICE)
    sorted_columns = sorted_columns.to(DEVICE)
    unsorted_indptr = unsorted_indptr.to(DEVICE)
    unsorted_columns = unsorted_columns.to(DEVICE)

    _bench("sorted", sorted_indptr, sorted_columns, None, True)
    _bench("sorted+data", sorted_indptr, sorted_columns, data, True)
    _bench("unsorted", unsorted_indptr, unsorted_columns, None, False)
    _bench("unsorted+data", unsorted_indptr, unsorted_columns, data, False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
