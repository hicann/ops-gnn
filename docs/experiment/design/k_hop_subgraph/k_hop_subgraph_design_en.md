<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# k_hop_subgraph Operator Design

## Goal and Semantics

`ops_gnn.k_hop_subgraph` mirrors `torch_geometric.utils.k_hop_subgraph` on
Ascend A2/A3 (arch22 / `dav-2201`). It accepts a `[2, E]` int32/int64 COO
`edge_index`, a seed `node_idx` (int, list/tuple or 1-D integer tensor), and a
non-negative `num_hops`, returning `(subset, edge_index, mapping, edge_mask)`:

- `subset`: ascending unique node ids reachable within k hops, typing/device
  matching `edge_index`;
- `edge_index`: filtered `[2, K]` edges preserving original edge order;
  relabeled to positions in `subset` when `relabel_nodes=True`;
- `mapping`: subset position for every input `node_idx` entry (duplicates kept);
- `edge_mask`: bool mask of length `E`.

`flow="source_to_target"` (default) walks incoming edges to the center
(`center=edge_index[1]`, `neighbor=edge_index[0]`); `target_to_source` swaps
the roles. `directed=True` uses the accumulated hop-traversal mask;
`directed=False` uses the induced mask over the final subset. With
`num_hops=0`, these become an all-false mask or the induced edges among seeds.

## Architecture

Only `arch22` is implemented:

- `csrc/npu/k_hop_subgraph/op_host/k_hop_subgraph.cpp`: validates
  dtype/device/shape, flow/hops/num_nodes, edge and seed ranges; infers
  `num_nodes` from the largest edge endpoint (or seed when the graph has no
  edges); allocates mask/frontier/preserved/rank and output buffers; constructs
  `KHopSubgraphTiling` and a launch-args object; launches the kernel on the
  current NPU stream, synchronizes once to read `(subset_size, kept_edges)`,
  and narrows exact outputs.
- `csrc/npu/k_hop_subgraph/op_kernel/arch22/k_hop_subgraph_kernel.h`: single-AIV
  sequential implementation:
  1. `InitializeFrontier` marks seeds in `subsetMask` and `frontierA`;
  2. `RunHops` alternately clears/scans `frontierA/B` over all edges, marks
     `preserved[e]` when the center is in the current frontier and adds the
     neighbor to `next` and `subsetMask`, stopping when the frontier is empty;
  3. `BuildSortedSubset` scans `0..N-1` to emit sorted `subset` and `rank`, then
     writes `mapping` in input seed order;
  4. `BuildEdges` scans original edges in order, computes `edge_mask`
     (`preserved` for directed, both endpoints in subset otherwise), writes kept
     endpoints (relabeled via `rank` when requested) into a `[2, E]` staging
     buffer, and the host packs the first `K` columns into `[2, K]`.
- The kernel is instantiated for int32/int64 as
  `k_hop_subgraph_int32_kernel` / `k_hop_subgraph_int64_kernel`.
- `python/ops_gnn/k_hop_subgraph.py` normalizes `node_idx` to NPU tensors with
  `edge_index`'s dtype, validates arguments and calls
  `_pybind.k_hop_subgraph`.

## Validation

Tests live in `test/k_hop_subgraph/arch22/`:

- `golden.py`: pure-Python reference and invariant checker;
- `test_k_hop_subgraph.py`: PyG examples, int32/int64, all
  flow/directed/relabel combinations, explicit PyG expected values for both
  flow directions plus directed/relabel edge-order and mapping cases, 0–3 hops,
  duplicate/empty seeds, empty graphs, self loops/parallel edges, non-contiguous
  inputs, non-default streams and invalid arguments;
- `benchmark_k_hop_subgraph.py`: random-graph end-to-end latency benchmark.
