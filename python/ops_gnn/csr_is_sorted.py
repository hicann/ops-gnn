# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public csr_is_sorted API."""

import torch

from . import _pybind
from .typing import Tensor

_OP_NAME = "csr_is_sorted"


def _check_index_tensor(tensor: torch.Tensor, name: str) -> None:
    """Reject an argument that cannot be a CSR index array."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dim() != 1:
        raise ValueError(f"{name} must be 1-D, got {tensor.dim()}-D")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} dtype must be int32 or int64, got {tensor.dtype}")


def _check_inputs(indptr: torch.Tensor, indices: torch.Tensor) -> None:
    """Validate the CSR index pair before the native call."""
    _check_index_tensor(indptr, "indptr")
    _check_index_tensor(indices, "indices")
    if indptr.device != indices.device:
        raise ValueError(
            f"indptr and indices must be on the same device, got "
            f"{indptr.device} and {indices.device}")
    if indptr.dtype != indices.dtype:
        raise TypeError(
            f"indptr and indices dtype must match, got {indptr.dtype} and {indices.dtype}")
    if indptr.device.type != "npu":
        raise RuntimeError(f"{_OP_NAME} requires Ascend NPU tensors")
    if indptr.numel() < 1:
        raise ValueError("indptr must hold at least one boundary")


def csr_is_sorted(indptr: Tensor, indices: Tensor) -> bool:
    """Return whether every CSR row has non-decreasing column ids.

    The semantic source is DGL's ``aten::CSRIsSorted``: each row range
    ``[indptr[r], indptr[r + 1])`` of ``indices`` is checked in ascending
    order. Equal (duplicate) column ids count as sorted; only a strictly
    descending adjacent pair fails. Empty rows, an empty graph and a single
    stored entry are sorted.

    The CSR metadata is checked strictly on the host: ``indptr`` must start at
    0, be non-decreasing and end at ``indices.numel()``. Column ids are only
    compared, not range-checked (the API has no ``num_cols`` argument). The
    operator returns a host ``bool``, so the device verdict is read back and
    the call synchronizes. It uses the current NPU stream, copies
    non-contiguous inputs into temporaries, does not modify its inputs, and
    has no autograd support.

    The operator is implemented for Ascend 950 (arch35). It supports int32 and
    int64 index arrays; ``indptr`` and ``indices`` must share one dtype and
    device. The matrix must satisfy ``num_rows <= INT32_MAX`` and
    ``nnz <= INT32_MAX``.

    Parameters
    ----------
    indptr : Tensor
        1-D int32/int64 tensor of length ``num_rows + 1`` on the NPU. It must
        start at 0, be non-decreasing and end at ``indices.numel()``.
    indices : Tensor
        1-D int32/int64 tensor on the NPU with the stored column ids, same
        dtype and device as ``indptr``.

    Returns
    -------
    bool
        ``True`` when every row is non-decreasing, ``False`` otherwise.

    Raises
    ------
    TypeError
        An argument is not a tensor or has a dtype other than int32/int64, or
        the two dtypes differ.
    ValueError
        A tensor is not 1-D, the tensors live on different devices, or
        ``indptr`` is empty.
    RuntimeError
        A tensor is not on an Ascend NPU, the CSR metadata is malformed, or
        the matrix exceeds the int32 size limit.

    Example
    -------
    >>> import torch
    >>> import ops_gnn
    >>> indptr = torch.tensor([0, 3, 5, 5], dtype=torch.int64, device="npu")
    >>> indices = torch.tensor([0, 1, 1, 2, 3], dtype=torch.int64, device="npu")
    >>> ops_gnn.csr_is_sorted(indptr, indices)
    True
    >>> bad = torch.tensor([0, 2, 1, 2, 3], dtype=torch.int64, device="npu")
    >>> ops_gnn.csr_is_sorted(indptr, bad)
    False
    """
    _check_inputs(indptr, indices)
    return _pybind.csr_is_sorted(indptr, indices)
