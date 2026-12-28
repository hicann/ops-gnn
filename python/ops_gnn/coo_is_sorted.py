# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public COOIsSorted API."""

from typing import Tuple

from . import _pybind
from .typing import Tensor


def coo_is_sorted(row: Tensor, col: Tensor) -> Tuple[bool, bool]:
    """Check whether a COO edge list is sorted by row and by (row, col).

    Aligns with DGL ``aten::COOIsSorted``: returns ``(row_sorted, col_sorted)``
    where ``row_sorted`` is true when rows are non-decreasing, and
    ``col_sorted`` is true when rows are non-decreasing **and** columns are
    non-decreasing inside every equal-row run. A list with at most one edge is
    trivially sorted. ``col_sorted`` is always false when ``row_sorted`` is
    false. Node id values are only compared, never range-checked.

    The result is returned as host booleans, so the call synchronizes the
    device flag read before returning.

    Args:
        row: 1-D NPU int32 or int64 tensor of source node ids, length E.
        col: 1-D NPU int32 or int64 tensor of destination node ids, length E,
            same dtype/device/length as ``row``.

    Returns:
        ``(row_sorted, col_sorted)`` as a tuple of Python ``bool``.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> row = torch.tensor([0, 0, 1], device='npu')
        >>> col = torch.tensor([2, 1, 0], device='npu')
        >>> ops_gnn.coo_is_sorted(row, col)
        (True, False)
    """
    return _pybind.coo_is_sorted(row, col)
