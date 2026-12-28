# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""COOIsSorted A2/A3 public-interface latency benchmark (milliseconds).

The operator returns host booleans, so every measured call already synchronizes
the device flag read; the reported time is the wall-clock average of the whole
call. Variants: sorted, unsorted_col (full scan until a row violation) and
unsorted_row (row violation at the first pair, early exit per block).
"""

import argparse
import logging
import os
import time

import ops_gnn
import torch

EDGE_COUNTS = (100_000, 1_000_000, 10_000_000)
VARIANTS = ("sorted", "unsorted_col", "unsorted_row")
DTYPES = {"int32": torch.int32, "int64": torch.int64}
DEGREE = 16


def setup_device(name):
    device = torch.device(name)
    if device.type == "npu":
        index = device.index if device.index is not None else int(os.getenv("NPU_DEVICE_ID", "0"))
        torch.npu.set_device(index)
        return torch.device(f"npu:{index}")
    return device


def synchronize(device):
    if device.type == "npu":
        torch.npu.synchronize()


def make_inputs(edges, variant, dtype, device):
    ids = torch.arange(edges, dtype=torch.int64, device=device)
    rows = ids // DEGREE
    cols = ids % DEGREE
    if variant == "unsorted_col":
        cols = DEGREE - 1 - cols
    elif variant == "unsorted_row":
        rows = rows.flip(0)
    return rows.to(dtype), cols.to(dtype)


@torch.no_grad()
def bench(inputs, config, device):
    row, col = inputs
    warmup, iters = config
    for _ in range(warmup):
        ops_gnn.coo_is_sorted(row, col)
    synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        ops_gnn.coo_is_sorted(row, col)
    synchronize(device)
    return (time.perf_counter() - start) / iters * 1000.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iter", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--dtype", default="int64", choices=tuple(DTYPES))
    args = parser.parse_args()
    if args.iter <= 0 or args.warmup < 0:
        parser.error("--iter must be positive and --warmup must be nonnegative")
    device = setup_device(args.device)
    if device.type != "npu":
        parser.error("benchmark_coo_is_sorted requires an Ascend NPU")
    return args, device


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args, device = parse_args()
    dtype = DTYPES[args.dtype]
    logging.info("device=%s dtype=%s iter=%d warmup=%d",
                 torch.npu.get_device_name(device.index), args.dtype, args.iter, args.warmup)
    for edges in EDGE_COUNTS:
        for variant in VARIANTS:
            inputs = make_inputs(edges, variant, dtype, device)
            latency = bench(inputs, (args.warmup, args.iter), device)
            result = ops_gnn.coo_is_sorted(*inputs)
            logging.info("edges=%9d variant=%-12s latency_ms=%8.3f result=%s",
                         edges, variant, latency, result)


if __name__ == "__main__":
    main()
