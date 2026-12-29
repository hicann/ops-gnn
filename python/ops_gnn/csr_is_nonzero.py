# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CSR structural existence queries on Ascend NPU."""

from . import _pybind
from .typing import Tensor


def csr_is_nonzero(
    indptr: Tensor,
    indices: Tensor,
    rows: Tensor,
    cols: Tensor,
) -> Tensor:
    """Return 1 for each stored ``(row, col)`` entry that exists in a CSR matrix.

    This mirrors DGL ``aten::CSRIsNonZero``: it checks structural presence only
    and ignores any value array. A row segment is scanned in storage order, so
    unsorted columns and duplicate edges are accepted; repeated queries are
    evaluated independently.

    Args:
        indptr: 1-D NPU int32/int64 boundary array with ``num_rows + 1``
            entries. It must start at 0, end at ``indices.numel()`` and be
            non-decreasing.
        indices: 1-D NPU int32/int64 stored columns, with the dtype and device
            of ``indptr``.
        rows: 1-D NPU query rows with the index dtype and device. Its length
            must equal ``len(cols)``, or either side must have length 1.
        cols: 1-D NPU query columns with the index dtype and device. Both query
            sides must be empty together or non-empty together.

    Returns:
        A 1-D NPU tensor of length ``max(len(rows), len(cols))`` with the query
        dtype. One marks a hit and zero marks a miss. Queries are returned in
        input order. A row outside ``[0, num_rows)`` is a miss; a column outside
        the matrix is also a miss.

    Notes:
        The operator does not take a value array because the answer is purely
        structural. It validates the CSR boundaries on the host, which reads a
        few boundary flags back and synchronizes once before the query kernel is
        launched. The query kernel then runs on the current NPU stream without a
        post-launch host wait. Non-contiguous inputs are copied and synchronize
        around that copy. No autograd support is provided.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> indptr = torch.tensor([0, 3, 5, 5], dtype=torch.int64, device="npu")
        >>> indices = torch.tensor([1, 2, 4, 0, 3], dtype=torch.int64, device="npu")
        >>> rows = torch.tensor([0, 0, 2], dtype=torch.int64, device="npu")
        >>> cols = torch.tensor([2, 3, 0], dtype=torch.int64, device="npu")
        >>> ops_gnn.csr_is_nonzero(indptr, indices, rows, cols)
        tensor([1, 0, 0], device='npu:0')
    """
    return _pybind.csr_is_nonzero(indptr, indices, rows, cols)


def csr_is_nonzero_scalar(
    indptr: Tensor,
    indices: Tensor,
    row: int,
    col: int,
    num_cols: int,
) -> bool:
    """Return whether one ``(row, col)`` entry exists in a CSR matrix.

    This is the host-boolean counterpart of DGL's scalar ``CSRIsNonZero``
    overload. Unlike the batch entry, ``row`` and ``col`` must lie inside the
    matrix: ``0 <= row < num_rows`` and ``0 <= col < num_cols``. ``num_cols``
    carries the matrix width that a bare ``(indptr, indices)`` pair cannot
    express.

    Args:
        indptr: 1-D NPU int32/int64 boundary array with ``num_rows + 1``
            entries. It must start at 0, end at ``indices.numel()`` and be
            non-decreasing.
        indices: 1-D NPU int32/int64 stored columns, with the dtype and device
            of ``indptr``.
        row: Row id to query, an integer in ``[0, num_rows)``.
        col: Column id to query, an integer in ``[0, num_cols)``.
        num_cols: Non-negative column count of the CSR matrix.

    Returns:
        ``True`` if the row contains a stored entry for ``col``, otherwise
        ``False``.

    Notes:
        The call creates a one-query pair and reuses the batch kernel. It
        synchronizes before returning the host boolean, so it is intended for
        individual lookups; use :func:`csr_is_nonzero` for bulk queries.
        Boundary and out-of-range errors are raised before the query is
        launched. The host boolean is not a tensor and does not participate in
        autograd.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> indptr = torch.tensor([0, 3, 5, 5], dtype=torch.int64, device="npu")
        >>> indices = torch.tensor([1, 2, 4, 0, 3], dtype=torch.int64, device="npu")
        >>> ops_gnn.csr_is_nonzero_scalar(indptr, indices, 0, 2, 8)
        True
    """
    return _pybind.csr_is_nonzero_scalar(indptr, indices, row, col, num_cols)
