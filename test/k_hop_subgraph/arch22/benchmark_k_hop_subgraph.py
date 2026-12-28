# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Latency benchmark for k_hop_subgraph on Ascend A2/A3 (arch22)."""

import argparse
import logging
import os
import time

import torch

_LOGGER = logging.getLogger(__name__)


def build_edge_index(num_nodes, num_edges, seed=0):
    generator = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    return torch.stack((src, dst), dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=2048)
    parser.add_argument("--edges", type=int, default=32768)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iter", type=int, default=20)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    import torch_npu  # noqa: F401
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    import ops_gnn

    edge_index = build_edge_index(args.nodes, args.edges).npu()
    seeds = torch.arange(args.seeds, dtype=torch.int64) % args.nodes
    for _ in range(args.warmup):
        ops_gnn.k_hop_subgraph(seeds, args.hops, edge_index, relabel_nodes=True)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(args.iter):
        ops_gnn.k_hop_subgraph(seeds, args.hops, edge_index, relabel_nodes=True)
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / args.iter
    _LOGGER.info(
        "k_hop_subgraph nodes=%d edges=%d seeds=%d hops=%d: %.3f ms/call",
        args.nodes, args.edges, args.seeds, args.hops, elapsed_ms)


if __name__ == "__main__":
    main()
