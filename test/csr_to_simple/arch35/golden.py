# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for ``csr_to_simple``."""

import torch


def _payload(indices, data):
    if data is not None:
        return data.detach().cpu().to(indices.dtype)
    return torch.arange(indices.numel(), dtype=indices.dtype)


def _check_metadata(indptr, indices, data):
    if indptr.numel() < 1:
        raise ValueError("indptr must hold at least one boundary")
    pointer = indptr.detach().cpu().to(indices.dtype).tolist()
    columns = indices.detach().cpu().tolist()
    rows = len(pointer) - 1
    if pointer[0] != 0:
        raise ValueError("indptr must start at 0")
    if pointer[rows] != len(columns):
        raise ValueError("indptr must end at indices.numel()")
    for row in range(rows):
        if pointer[row] > pointer[row + 1]:
            raise ValueError("indptr must be non-decreasing")
    for col in columns:
        if col < 0 or col >= 2**31 - 1:
            raise ValueError("column ids must be in [0, INT32_MAX)")
    if data is not None and data.numel() != indices.numel():
        raise ValueError("data must hold one value per stored entry")
    return pointer, columns


def _check_permutation(payload, edges):
    seen = [False] * edges
    for eid in payload.tolist():
        if eid < 0 or eid >= edges or seen[eid]:
            raise ValueError("data must be a permutation of [0, E)")
        seen[eid] = True


def _row_groups(row_pairs):
    groups = []
    for col, eid in row_pairs:
        if groups and groups[-1][0] == col:
            groups[-1][1].append(eid)
        else:
            groups.append([col, [eid]])
    return groups


def csr_to_simple_reference(indptr, indices, data=None, is_sorted=False):
    """Return ``(out_indptr, out_indices, count, edge_map)`` on CPU.

    The reference mirrors DGL's ``CSRToSimple``: rows are optionally sorted by
    ascending column, equal adjacent columns are merged, ``count`` is the
    multiplicity of every output edge and ``edge_map`` is indexed by the
    original edge id (``data`` when supplied, otherwise the storage position).
    """
    pointer, columns = _check_metadata(indptr, indices, data)
    payload = _payload(indices, data)
    edges = len(columns)
    _check_permutation(payload, edges)
    payload_list = payload.tolist()
    out_indptr = [0] * (len(pointer))
    out_indices = []
    counts = []
    edge_map = [-1] * edges
    for row in range(len(pointer) - 1):
        begin = pointer[row]
        end = pointer[row + 1]
        pairs = [(columns[p], payload_list[p]) for p in range(begin, end)]
        if not is_sorted:
            pairs.sort(key=lambda pair: pair[0])
        groups = _row_groups(pairs)
        for col, eids in groups:
            new_id = len(out_indices)
            out_indices.append(col)
            counts.append(len(eids))
            for eid in eids:
                edge_map[eid] = new_id
        out_indptr[row + 1] = len(out_indices)
    dtype = indices.dtype
    return (
        torch.tensor(out_indptr, dtype=dtype),
        torch.tensor(out_indices, dtype=dtype),
        torch.tensor(counts, dtype=dtype),
        torch.tensor(edge_map, dtype=dtype),
    )
