# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference for COOIsSorted (DGL aten::COOIsSorted semantics)."""


def _as_list(value):
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _pair_sorted(row_values, col_values, position):
    row0, row1 = row_values[position], row_values[position + 1]
    if row0 > row1:
        return False, False
    if row0 == row1 and col_values[position] > col_values[position + 1]:
        return True, False
    return True, True


def cpu_reference(row, col):
    """Return ``(row_sorted, col_sorted)`` matching DGL's CPU implementation."""
    row_values = _as_list(row)
    col_values = _as_list(col)
    if len(row_values) <= 1:
        return True, True
    row_sorted = True
    col_sorted = True
    for position in range(len(row_values) - 1):
        if row_sorted:
            row_ok, col_ok = _pair_sorted(row_values, col_values, position)
            row_sorted = row_ok
            col_sorted = col_sorted and col_ok
    return row_sorted, col_sorted and row_sorted
