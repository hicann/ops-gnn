# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reproducible A2/A3 random_walk benchmark: explicit shapes, public Python call."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import torch
import ops_gnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import benchmark_utils as bu  # noqa: E402


def _regular_coo(num_nodes, degree, seed, dtype):
    generator = torch.Generator().manual_seed(seed)
    col = torch.randint(num_nodes, (num_nodes, degree), generator=generator,
                        dtype=dtype).sort(dim=1).values.flatten()
    row = torch.arange(num_nodes, dtype=dtype).repeat_interleave(degree)
    return row, col


def main():
    bu.configure_benchmark_logging()
    parser = argparse.ArgumentParser(description="Benchmark ops_gnn.random_walk on arch22")
    bu.add_common_bench_args(parser, default_iter=20, default_warmup=5)
    parser.add_argument("--n-walks", type=int, nargs="+", default=[8192, 65536])
    parser.add_argument("--walk-length", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--degree", type=int, default=8)
    args = bu.validate_bench_args(parser, parser.parse_args())
    if any(value <= 0 for value in args.walk_length):
        parser.error("walk lengths must be positive")
    torch.npu.set_device(0)
    num_nodes = 65536
    rows = []
    row, col = _regular_coo(num_nodes, args.degree, args.seed, torch.long)
    row_npu, col_npu = row.npu(), col.npu()
    for count in args.n_walks:
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()
        for length in args.walk_length:
            samples, _ = bu.measure_npu_samples(
                lambda walk_len=length: ops_gnn.random_walk(
                    row_npu, col_npu, start, walk_len, coalesced=True, return_edge_indices=True),
                args.warmup, args.iter,
            )
            steps = count * length
            median = statistics.median(samples)
            record = {"operator": "random_walk", "arch": "arch22", "dtype": "int64",
                      "num_nodes": num_nodes, "degree": args.degree, "num_walks": count,
                      "walk_length": length, "steps": steps, "median_ms": median,
                      "min_ms": min(samples), "max_ms": max(samples),
                      "steps_per_second": steps / (median / 1e3) if median else None}
            rows.append(record)
            bu.emit_row(record, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({"device": torch.npu.get_device_name(0), "rows": rows},
                      handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
