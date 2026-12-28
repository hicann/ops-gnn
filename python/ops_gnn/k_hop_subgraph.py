# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""PyG-compatible k-hop subgraph extraction on Ascend NPU."""

__all__ = ["k_hop_subgraph"]

from typing import List, Optional, Tuple, Union

import torch
from torch import Tensor

from . import _pybind

_FLOW_CODES = {
    "source_to_target": 0,
    "target_to_source": 1,
}


def _validate_edge_index(edge_index: Tensor) -> None:
    if not isinstance(edge_index, Tensor):
        raise TypeError(
            f"k_hop_subgraph: edge_index must be a torch.Tensor, got {type(edge_index).__name__}")
    if edge_index.device.type != "npu":
        raise ValueError("k_hop_subgraph: edge_index must be an NPU tensor")
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"k_hop_subgraph: edge_index must have shape [2, E], got {list(edge_index.shape)}")
    if edge_index.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"k_hop_subgraph: edge_index dtype must be int32 or int64, got {edge_index.dtype}")


def _validate_options(num_hops: int, relabel_nodes: bool, num_nodes: Optional[int],
                      flow: str, directed: bool) -> None:
    if isinstance(num_hops, bool) or not isinstance(num_hops, int):
        raise TypeError("k_hop_subgraph: num_hops must be an int")
    if num_hops < 0:
        raise ValueError("k_hop_subgraph: num_hops must be non-negative")
    if not isinstance(relabel_nodes, bool):
        raise TypeError("k_hop_subgraph: relabel_nodes must be a bool")
    if num_nodes is not None:
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, int):
            raise TypeError("k_hop_subgraph: num_nodes must be an int or None")
        if num_nodes < 0:
            raise ValueError("k_hop_subgraph: num_nodes must be non-negative")
    if not isinstance(directed, bool):
        raise TypeError("k_hop_subgraph: directed must be a bool")
    if not isinstance(flow, str):
        raise TypeError("k_hop_subgraph: flow must be a string")
    if flow not in _FLOW_CODES:
        raise ValueError(
            "k_hop_subgraph: flow must be 'source_to_target' or 'target_to_source'")


def _normalize_node_idx(node_idx: Union[int, List[int], Tuple[int, ...], Tensor],
                        edge_index: Tensor) -> Tensor:
    dtype = edge_index.dtype
    device = edge_index.device
    if isinstance(node_idx, bool):
        raise TypeError("k_hop_subgraph: node_idx must not be a bool")
    if isinstance(node_idx, int):
        return torch.tensor([node_idx], dtype=dtype, device=device)
    if isinstance(node_idx, (list, tuple)):
        for index, value in enumerate(node_idx):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"k_hop_subgraph: node_idx[{index}] must be an int, got {type(value).__name__}")
        return torch.tensor(list(node_idx), dtype=dtype, device=device)
    if isinstance(node_idx, Tensor):
        if node_idx.dim() != 1:
            raise ValueError("k_hop_subgraph: node_idx tensor must be one-dimensional")
        if node_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError(
                f"k_hop_subgraph: node_idx dtype must be int32 or int64, got {node_idx.dtype}")
        return node_idx.to(device=device, dtype=dtype).contiguous()
    raise TypeError(
        "k_hop_subgraph: node_idx must be an int, list/tuple of ints, or a 1-D integer Tensor")


def k_hop_subgraph(
    node_idx: Union[int, List[int], Tuple[int, ...], Tensor],
    num_hops: int,
    edge_index: Tensor,
    relabel_nodes: bool = False,
    num_nodes: Optional[int] = None,
    flow: str = "source_to_target",
    directed: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Extract the induced subgraph around ``node_idx`` within ``num_hops`` hops.

    This is the Ascend NPU counterpart of
    :func:`torch_geometric.utils.k_hop_subgraph`. ``edge_index`` is a ``[2, E]``
    COO tensor on NPU; the kernel walks the graph hop by hop, filters edges and
    emits the result in the same order as the PyG reference.

    Args:
        node_idx: Seed node id, list/tuple of ids, or 1-D int32/int64 tensor.
            Tensor/CPU inputs are moved to ``edge_index``'s device and dtype.
        num_hops: Number of hops to expand (non-negative).
        edge_index: ``[2, E]`` int32/int64 NPU COO edge list.
        relabel_nodes: When ``True``, relabel returned edge endpoints to their
            positions in the sorted ``subset``. (default: ``False``)
        num_nodes: Optional node count used to validate/walk node ids. When
            omitted it is inferred from the largest edge endpoint (or seed id
            for a graph without edges).
        flow: ``"source_to_target"`` follows incoming edges to seed nodes
            (message-passing flow, default); ``"target_to_source"`` follows
            outgoing edges.
        directed: When ``True`` keep the edges traversed during the hop walk
            (PyG directed semantics); when ``False`` return the induced subgraph
            mask over the final subset. (default: ``False``)

    Returns:
        ``(subset, edge_index, mapping, edge_mask)``:

        - ``subset``: sorted ascending unique node ids in the k-hop subgraph,
          dtype/device matching ``edge_index``;
        - ``edge_index``: filtered ``[2, K]`` COO edges (relabeled when
          ``relabel_nodes=True``) preserving the original edge order;
        - ``mapping``: for every input ``node_idx`` entry, its position in
          ``subset`` (dtype/device matching ``edge_index``);
        - ``edge_mask``: bool mask of length ``E`` selecting kept edges.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> edge_index = torch.tensor([[0, 1, 2, 3, 4, 5],
        ...                            [2, 2, 4, 4, 6, 6]], device="npu")
        >>> subset, edge_index, mapping, edge_mask = ops_gnn.k_hop_subgraph(
        ...     6, 2, edge_index, relabel_nodes=True)
        >>> subset.cpu().tolist(), mapping.cpu().tolist()
        ([2, 3, 4, 5, 6], [4])
    """
    _validate_edge_index(edge_index)
    _validate_options(num_hops, relabel_nodes, num_nodes, flow, directed)
    seed_tensor = _normalize_node_idx(node_idx, edge_index)
    num_nodes_value = -1 if num_nodes is None else num_nodes
    result = _pybind.k_hop_subgraph(
        seed_tensor, edge_index.contiguous(), num_hops, relabel_nodes,
        num_nodes_value, _FLOW_CODES[flow], directed,
    )
    return tuple(result)
