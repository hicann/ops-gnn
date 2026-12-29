# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent pure-PyTorch CPU reference for CSRIsNonZero.

The reference mirrors the Ascend contract for valid CSR metadata and query
shapes. It deliberately contains no ops_gnn import so the test suite can use it
as an independent oracle.
"""

import torch


def _as_list(value):
    return value.tolist() if torch.is_tensor(value) else list(value)


def _broadcast_plan(rows, cols):
    row_len = len(rows)
    col_len = len(cols)
    if (row_len == 0) != (col_len == 0):
        raise ValueError("rows and cols must both be empty or both be non-empty")
    if row_len != col_len and row_len != 1 and col_len != 1:
        raise ValueError("rows and cols must have equal lengths or one side length one")
    row_stride = 0 if row_len == 1 and col_len != 1 else 1
    col_stride = 0 if col_len == 1 and row_len != 1 else 1
    return row_stride, col_stride, max(row_len, col_len)


def _row_contains(indptr, indices, row, col):
    num_rows = len(indptr) - 1
    if row < 0 or row >= num_rows:
        return 0
    begin = max(indptr[row], 0)
    end = min(indptr[row + 1], len(indices))
    for position in range(begin, end):
        if indices[position] == col:
            return 1
    return 0


def csr_is_nonzero_reference(indptr, indices, rows, cols):
    """Return the expected 1-D 0/1 CPU tensor for a batch CSR query."""
    indptr_values = _as_list(indptr)
    index_values = _as_list(indices)
    row_values = _as_list(rows)
    col_values = _as_list(cols)
    row_stride, col_stride, length = _broadcast_plan(row_values, col_values)

    hits = []
    for position in range(length):
        row = row_values[position * row_stride]
        col = col_values[position * col_stride]
        hits.append(_row_contains(indptr_values, index_values, row, col))

    dtype = rows.dtype if torch.is_tensor(rows) else torch.int64
    return torch.tensor(hits, dtype=dtype)


def csr_is_nonzero_scalar_reference(indptr, indices, row, col, num_cols):
    """Return the expected host boolean for a valid single CSR query."""
    num_rows = len(_as_list(indptr)) - 1
    if num_cols < 0:
        raise ValueError("num_cols must be non-negative")
    if row < 0 or row >= num_rows:
        raise IndexError("row is outside the matrix")
    if col < 0 or col >= num_cols:
        raise IndexError("col is outside the matrix")
    return bool(
        csr_is_nonzero_reference(
            indptr,
            indices,
            torch.tensor([row], dtype=torch.int64),
            torch.tensor([col], dtype=torch.int64),
        )[0]
    )
