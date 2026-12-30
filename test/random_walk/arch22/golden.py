# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference of the arch22 random_walk contract.

Unlike the arch35 golden, this file does **not** re-implement Philox. The
arch22 kernel is a *consumer* of framework-generated random words: every
draw it uses comes, bit for bit, from the tensor ``torch.rand`` would have
produced for the same generator seed. That equivalence is the source
project's own contract (``Test/unit/test_rw_npu.py``): the tests capture
``torch.rand((count, length), device='npu')`` after ``manual_seed`` and
replay the kernel's step-major walk from those captured draws.

The reference below is therefore a **walk replayer**: given the CSR and a
``[count, length]`` float32 draws matrix it advances every walk step by
step exactly as the kernel's scalar path does -- uniform slot
``floor(u * degree)`` (clamped), biased CDF with weights (return ``1/p``,
adjacent ``1``, distant ``1/q``), and isolated / out-of-range nodes freezing
in place with edge ``-1``. Only the framework's float draw comes from
hardware; every integer decision is CPU code here.

The arithmetic is emulated in IEEE float32 (``_f32``), because the kernel
evaluates ``u * degree`` and the CDF accumulate/compare in float32. A
float64 replay would agree on all but measure-zero boundary draws; the
float32 emulation agrees on every draw by construction.

This suite is independent of ``test/random_walk/arch35`` and does not
import its golden.

All helpers work on CPU tensors.
"""

__all__ = [
    "csr_from_coo",
    "uniform_walk",
    "biased_walk",
    "check_walk_contract",
    "check_uniform_slots",
]

import torch


def _f32(value):
    """Round a Python float to IEEE float32, as the kernel's ``float`` does."""
    return torch.tensor(value, dtype=torch.float32).item()


def csr_from_coo(row, col, num_nodes):
    """Build CSR the way the wrapper does: stable sort by row, then pointers.

    Returns ``(rowptr, csr_col, order)`` where ``order`` is the stable-sort
    permutation applied to the edge list.
    """
    row = torch.as_tensor(row, dtype=torch.long)
    col = torch.as_tensor(col, dtype=torch.long)
    order = torch.argsort(row, stable=True)
    row = row[order]
    col = col[order]
    rowptr = torch.zeros(num_nodes + 1, dtype=torch.long)
    rowptr[1:] = torch.bincount(row, minlength=num_nodes).cumsum(0)
    return rowptr, col, order


def _clamped_draw(draw):
    u = _f32(float(draw))
    if u < 0.0:
        u = 0.0
    if u >= 1.0:
        u = _f32(0.99999994)
    return u


def _slot(draw, degree):
    """Uniform offset ``static_cast<int64_t>(u * degree)`` in float32."""
    return int(_f32(_clamped_draw(draw) * _f32(float(degree))))


def uniform_walk(rowptr, col, start, draws):
    """Replay the uniform walk from captured draws.

    ``draws`` is ``[count, length]`` float32 CPU. Returns int64 nodes
    ``[count, length + 1]`` and edges ``[count, length]`` exactly as the
    kernel writes them: ``edge == -1`` and the node frozen when the current
    node is out of range or has degree 0.

    Vectorized per step (all walks at once); the arithmetic stays float32
    like the kernel's.
    """
    rowptr = torch.as_tensor(rowptr, dtype=torch.long).cpu()
    col = torch.as_tensor(col, dtype=torch.long).cpu()
    start = torch.as_tensor(start, dtype=torch.long).cpu()
    draws = torch.as_tensor(draws, dtype=torch.float32).cpu()
    n = rowptr.numel() - 1
    count, length = draws.shape
    nodes = torch.zeros((count, length + 1), dtype=torch.long)
    edges = torch.zeros((count, length), dtype=torch.long)
    nodes[:, 0] = start
    current = start.clone()
    safe = current.clamp(0, n - 1) if n > 0 else torch.zeros_like(current)
    for step in range(length):
        if n > 0:
            begin = rowptr[safe]
            degree = rowptr[safe + 1] - begin
        else:
            begin = torch.zeros_like(current)
            degree = torch.zeros_like(current)
        u = draws[:, step].clone()
        u = torch.where(u < 0.0, torch.zeros_like(u), u)
        u = torch.where(u >= 1.0, torch.full_like(u, 0.99999994), u)
        offset = (u * degree.to(torch.float32)).to(torch.long)
        offset = torch.minimum(offset, (degree - 1).clamp_min(0))
        active = (current >= 0) & (current < n) & (degree > 0)
        selected = torch.where(active, begin + offset, torch.full_like(begin, -1))
        edges[:, step] = selected
        if col.numel() > 0:
            next_node = torch.where(active, col[selected.clamp_min(0)], current)
        else:
            next_node = current.clone()
        nodes[:, step + 1] = next_node
        current = next_node
        if n > 0:
            safe = current.clamp(0, n - 1)
    return nodes, edges


def _has_edge(col, begin, end, candidate):
    for edge in range(begin, end):
        if int(col[edge]) == candidate:
            return True
    return False


def _weight(col, rowptr, previous, candidate, return_weight, far_weight):
    """``Weight<Local>``: candidate == previous -> 1/p, adjacent -> 1, else 1/q."""
    if candidate == previous:
        return return_weight
    begin = int(rowptr[previous])
    end = int(rowptr[previous + 1])
    return 1.0 if _has_edge(col, begin, end, candidate) else far_weight


def _biased_edge(rowptr, col, previous, node, draw, return_weight, far_weight):
    """CDF scan of ``ProcessWalks`` with float32 accumulation, exact.

    Scalar on purpose: the biased path only runs on small test graphs (a
    handful of nodes with one high-degree hub), where the per-walk cost is
    tiny and the left-to-right float32 order is easiest to keep exact.
    """
    begin = int(rowptr[node])
    end = int(rowptr[node + 1])
    degree = end - begin
    if previous < 0:
        offset = _slot(draw, degree)
        return begin + (offset if offset < degree else degree - 1)
    total = 0.0
    weights = []
    for edge in range(begin, end):
        weight = _weight(col, rowptr, previous, int(col[edge]),
                         return_weight, far_weight)
        weights.append(weight)
        total = _f32(total + weight)
    target = _f32(_clamped_draw(draw) * total)
    cumulative = 0.0
    for offset, weight in enumerate(weights):
        cumulative = _f32(cumulative + weight)
        if target < cumulative:
            return begin + offset
    return end - 1


def _select_biased_edge(rowptr, col, node, prev, draw, return_weight, far_weight, n):
    if not (0 <= node < n):
        return -1
    begin = int(rowptr[node])
    end = int(rowptr[node + 1])
    if end <= begin:
        return -1
    return _biased_edge(rowptr, col, prev, node, draw, return_weight, far_weight)


def biased_walk(rowptr, col, start, draws, p, q):
    """Replay the node2vec CDF walk from captured draws.

    ``return_weight`` and ``far_weight`` are ``1.0f / p`` and ``1.0f / q``
    evaluated in float32, exactly as ``Init`` stores them.
    """
    rowptr = torch.as_tensor(rowptr, dtype=torch.long).cpu()
    col = torch.as_tensor(col, dtype=torch.long).cpu()
    start = torch.as_tensor(start, dtype=torch.long).cpu()
    draws = torch.as_tensor(draws, dtype=torch.float32).cpu()
    return_weight = _f32(1.0 / _f32(float(p)))
    far_weight = _f32(1.0 / _f32(float(q)))
    n = rowptr.numel() - 1
    count, length = draws.shape
    nodes = torch.zeros((count, length + 1), dtype=torch.long)
    edges = torch.zeros((count, length), dtype=torch.long)
    nodes[:, 0] = start
    current = start.clone()
    previous = torch.full_like(start, -1)
    for step in range(length):
        for walk in range(count):
            node = int(current[walk])
            prev = int(previous[walk])
            edge = _select_biased_edge(
                rowptr, col, node, prev, draws[walk, step], return_weight, far_weight, n
            )
            edges[walk, step] = edge
            next_node = node if edge < 0 else int(col[edge])
            nodes[walk, step + 1] = next_node
            previous[walk] = node
            current[walk] = next_node
    return nodes, edges


def check_walk_contract(rowptr, col, start, nodes, edges, walk_length):
    """The documented legality contract.

    Works for *any* draw, so it also validates output that is not replayable.
    Raises ``AssertionError`` with the first fault; returns diagnostics.
    """
    rowptr = torch.as_tensor(rowptr, dtype=torch.long).cpu()
    col = torch.as_tensor(col, dtype=torch.long).cpu()
    start = torch.as_tensor(start, dtype=torch.long).cpu()
    nodes = torch.as_tensor(nodes, dtype=torch.long).cpu()
    edges = torch.as_tensor(edges, dtype=torch.long).cpu()
    n = rowptr.numel() - 1
    count = start.numel()
    if tuple(nodes.shape) != (count, walk_length + 1):
        raise AssertionError(f"nodes shape {tuple(nodes.shape)} != {(count, walk_length + 1)}")
    if tuple(edges.shape) != (count, walk_length):
        raise AssertionError(f"edges shape {tuple(edges.shape)} != {(count, walk_length)}")
    if not torch.equal(nodes[:, 0], start):
        raise AssertionError("walks must start at the requested node")
    if nodes.numel() and (nodes.min() < 0 or nodes.max() >= n):
        raise AssertionError("node id out of range")
    if edges.numel() and edges.min() < -1:
        raise AssertionError("edge id below -1")
    if edges.numel() and edges.max() >= col.numel():
        raise AssertionError("edge id outside the edge list")

    src, dst = nodes[:, :-1].contiguous(), nodes[:, 1:].contiguous()
    legal = edges >= 0
    if legal.any():
        safe = src.clamp(0, n - 1)
        begin = rowptr[safe]
        end = rowptr[safe + 1]
        if not torch.all((edges[legal] >= begin[legal]) & (edges[legal] < end[legal])):
            raise AssertionError("edge id outside the source CSR row")
        if not torch.equal(col[edges[legal]], dst[legal]):
            raise AssertionError("edge id and destination disagree")
    frozen = ~legal
    if frozen.any():
        if not torch.equal(src[frozen], dst[frozen]):
            raise AssertionError("isolated/out-of-range nodes must not move")
        safe = src.clamp(0, n - 1)
        degree = rowptr[safe + 1] - rowptr[safe]
        in_range = (src >= 0) & (src < n)
        stuck = in_range[frozen] & (degree[frozen] > 0)
        if stuck.any():
            raise AssertionError("a node with a non-empty CSR row used no edge")
    return {"samples": int(legal.sum())}


def check_uniform_slots(rowptr, nodes, edges, regular_degree):
    """Per-slot frequency of the uniform sampler must match ``1/degree``.

    Every node has the same degree, so the slot is
    ``edge - rowptr[source]``. With enough samples each slot must be hit
    with probability ``1/degree`` inside a 6-sigma band.
    Returns ``(observed, expected, tolerance, samples)``.
    """
    rowptr = torch.as_tensor(rowptr, dtype=torch.long).cpu()
    nodes = torch.as_tensor(nodes, dtype=torch.long).cpu()
    edges = torch.as_tensor(edges, dtype=torch.long).cpu()
    src = nodes[:, :-1].contiguous()
    legal = edges >= 0
    if not legal.any():
        raise AssertionError("no legal edges to test uniformity on")
    begin = rowptr[src[legal]]
    offset = edges[legal] - begin
    if int(offset.min()) < 0 or int(offset.max()) >= regular_degree:
        raise AssertionError("uniform slot outside [0, degree)")
    slots = torch.bincount(offset, minlength=regular_degree).double()
    samples = int(slots.sum())
    observed = slots / samples
    expected = 1.0 / regular_degree
    tolerance = 6.0 * (expected * (1.0 - expected) / samples) ** 0.5 + 1e-4
    deviation = float((observed - expected).abs().max())
    if deviation > tolerance:
        raise AssertionError(
            f"biased edge-slot frequencies: max deviation {deviation:.6f} > {tolerance:.6f}")
    return observed, expected, tolerance, samples