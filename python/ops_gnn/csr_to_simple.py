# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public csr_to_simple API."""

from typing import Optional, Tuple

import torch

from . import _pybind
from .typing import Tensor

_OP_NAME = "csr_to_simple"


def _check_id_tensor(tensor: torch.Tensor, name: str) -> None:
    """Reject an argument that cannot be an index array of the conversion."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dim() != 1:
        raise ValueError(f"{name} must be 1-D, got {tensor.dim()}-D")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} dtype must be int32 or int64, got {tensor.dtype}")


def csr_to_simple(
    indptr: Tensor,
    indices: Tensor,
    data: Optional[Tensor] = None,
    is_sorted: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Deduplicate the rows of an (N, M) CSR matrix on Ascend 950.

    Each row is reduced to one stored entry per distinct column, in ascending
    column order. The return value is ``(out_indptr, out_indices, count,
    edge_map)``: the row boundaries and unique columns of the CSR result, the
    number of original edges of every output edge, and the mapping from every
    original edge id to its output edge id. Without ``data`` the original edge
    id of a stored position is its position; a supplied ``data`` must be a
    permutation of ``[0, E)``. ``edge_map`` is indexed by original edge id, not
    by the CSR storage position.

    This aligns with DGL's ``aten::CSRToSimple``. The operator is implemented
    for Ascend 950 (arch35) and uses the current NPU stream.

    The unsorted path sorts the rows by column with torch operations on the
    NPU, then runs the SIMT count/scan/fill kernels; it does not use a CPU
    fallback. The kernel reads the number of output edges back to the host to
    size the result, and per-call scratch is released after the fill kernel, so
    the call synchronizes. Supplied ``data`` adds a device-sentinel validation
    read.

    Args:
        indptr (Tensor): 1-D ``torch.int32``/``torch.int64`` tensor on the NPU
            with the ``num_rows + 1`` row boundaries. It must start at 0, be
            non-decreasing and end at ``indices.numel()``.
        indices (Tensor): 1-D tensor on the NPU with the stored column ids, same
            dtype and device as ``indptr``. Columns must be non-negative and
            smaller than ``INT32_MAX``.
        data (Tensor, optional): 1-D int32/int64 tensor on the NPU with one
            original edge id per stored entry, same dtype and device as
            ``indices``. Its values must be a permutation of ``[0, E)``. When
            omitted, the edge id of a stored position is the position itself.
        is_sorted (bool, optional): When ``True``, every row of ``indices`` is
            assumed to be non-decreasing and no sorting or sortedness check is
            performed. When ``False`` (default), the operator sorts every row by
            column before deduplicating. (default ``False``)

    Returns:
        Tuple[Tensor, Tensor, Tensor, Tensor]: ``(out_indptr, out_indices,
        count, edge_map)``. All four are 1-D tensors on the same NPU with the
        dtype of ``indices``. ``out_indptr`` has length ``num_rows + 1``,
        ``out_indices`` and ``count`` have length ``U`` (the number of output
        edges), and ``edge_map`` has length ``E`` (the number of stored input
        entries). ``out_indices`` is ascending inside every row.

    Raises:
        TypeError: An argument is not a tensor, has a dtype other than
            int32/int64, the id dtypes disagree, or ``is_sorted`` is not a bool.
        ValueError: A tensor has the wrong rank, tensors live on different
            devices, ``indptr`` is empty, or ``data`` has the wrong length.
        RuntimeError: A tensor is not on an Ascend NPU, the CSR metadata is
            malformed, the sizes or column ids exceed the supported range,
            ``data`` is not a permutation of ``[0, E)``, or the operator is used
            on a build other than arch35.

    Example:
        >>> import torch
        >>> import ops_gnn
        >>> indptr = torch.tensor([0, 2, 5], dtype=torch.int64, device="npu")
        >>> indices = torch.tensor([1, 1, 0, 0, 2], dtype=torch.int64, device="npu")
        >>> out_indptr, out_indices, count, edge_map = ops_gnn.csr_to_simple(
        ...     indptr, indices, is_sorted=True)
        >>> out_indptr.cpu().tolist()
        [0, 1, 3]
        >>> out_indices.cpu().tolist()
        [1, 0, 2]
        >>> count.cpu().tolist()
        [2, 2, 1]
        >>> edge_map.cpu().tolist()
        [0, 0, 1, 1, 2]
    """
    _check_id_tensor(indptr, "indptr")
    _check_id_tensor(indices, "indices")
    if not isinstance(is_sorted, bool):
        raise TypeError(f"is_sorted must be a bool, got {type(is_sorted).__name__}")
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

    if data is not None:
        _check_id_tensor(data, "data")
        if data.device != indices.device:
            raise ValueError(
                f"data and indices must be on the same device, got "
                f"{data.device} and {indices.device}")
        if data.dtype != indices.dtype:
            raise TypeError(
                f"data dtype must match indices dtype, got {data.dtype} and {indices.dtype}")
        if data.numel() != indices.numel():
            raise ValueError(
                f"data must hold one value per stored entry, got "
                f"{data.numel()} for {indices.numel()}")

    return _pybind.csr_to_simple(indptr, indices, data, is_sorted)
