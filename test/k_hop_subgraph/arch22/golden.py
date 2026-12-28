# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU specification for PyG k_hop_subgraph."""

import torch


def require(condition, message="validation failed"):
    if not condition:
        raise AssertionError(message)


def _seed_list(node_idx):
    if isinstance(node_idx, int):
        return [node_idx]
    if isinstance(node_idx, torch.Tensor):
        return node_idx.detach().cpu().tolist()
    return list(node_idx)


def _infer_num_nodes(src, dst, seeds, num_nodes):
    if num_nodes is not None:
        return num_nodes
    if src:
        return max(max(src), max(dst)) + 1
    return (max(seeds) + 1) if seeds else 0


def _validate_node_ids(values, num_nodes):
    for value in values:
        require(0 <= value < num_nodes, "node id out of range")


def _walk_hops(center, neighbor, seeds, num_hops):
    preserved = [False] * len(center)
    visited = set(seeds)
    frontier = set(seeds)
    for _ in range(num_hops):
        if not frontier:
            break
        next_frontier = set()
        for edge, center_node in enumerate(center):
            if center_node in frontier:
                preserved[edge] = True
                next_frontier.add(neighbor[edge])
        visited.update(next_frontier)
        frontier = next_frontier
    return preserved, visited


def _build_edges(src, dst, visited, preserved, relabel_nodes, directed, rank):
    if directed:
        edge_mask = preserved
    else:
        edge_mask = [src[edge] in visited and dst[edge] in visited
                     for edge in range(len(src))]
    kept = [edge for edge, keep in enumerate(edge_mask) if keep]
    if relabel_nodes:
        out_src = [rank[src[edge]] for edge in kept]
        out_dst = [rank[dst[edge]] for edge in kept]
    else:
        out_src = [src[edge] for edge in kept]
        out_dst = [dst[edge] for edge in kept]
    return [out_src, out_dst], edge_mask


def reference(node_idx, num_hops, edge_index, relabel_nodes=False, num_nodes=None,
              flow="source_to_target", directed=False):
    """Return ``(subset, out_edge_index, mapping, edge_mask)`` as Python lists."""
    src = edge_index[0].detach().cpu().tolist()
    dst = edge_index[1].detach().cpu().tolist()
    seeds = _seed_list(node_idx)
    num_nodes = _infer_num_nodes(src, dst, seeds, num_nodes)
    _validate_node_ids(src + dst + seeds, num_nodes)
    if flow == "source_to_target":
        center, neighbor = dst, src
    else:
        center, neighbor = src, dst
    preserved, visited = _walk_hops(center, neighbor, seeds, num_hops)
    subset = sorted(visited)
    rank = {node: index for index, node in enumerate(subset)}
    out_edge, edge_mask = _build_edges(
        src, dst, visited, preserved, relabel_nodes, directed, rank)
    mapping = [rank[seed] for seed in seeds]
    return subset, out_edge, mapping, edge_mask


def check_invariants(node_idx, num_hops, edge_index, result, relabel_nodes=False,
                     num_nodes=None, flow="source_to_target", directed=False):
    """Validate shapes, masks and mapping against the independent reference."""
    subset, out_edge, mapping, edge_mask = result
    expected = reference(node_idx, num_hops, edge_index, relabel_nodes,
                         num_nodes, flow, directed)
    require(subset.cpu().tolist() == expected[0], "subset mismatch")
    require(out_edge.cpu().tolist() == expected[1], "edge_index mismatch")
    require(mapping.cpu().tolist() == expected[2], "mapping mismatch")
    require(edge_mask.cpu().tolist() == expected[3], "edge_mask mismatch")
    require(out_edge.shape[0] == 2, "edge_index first dimension must be 2")
    require(edge_mask.dtype == torch.bool, "edge_mask must be bool")
    require(edge_mask.numel() == edge_index.shape[1], "edge_mask length mismatch")
    require(mapping.dtype == edge_index.dtype, "mapping dtype mismatch")
    require(subset.dtype == edge_index.dtype, "subset dtype mismatch")
    require(out_edge.dtype == edge_index.dtype, "edge_index dtype mismatch")


def make_random_edge_index(num_nodes, num_edges, seed=0, dtype=torch.int64):
    generator = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=generator)
    edge_index = torch.stack((src, dst), dim=0)
    return edge_index.to(dtype)
