# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Spline basis and weight index on Ascend NPU."""

import torch

from ops_gnn import _pybind

from ops_gnn.typing import Tensor


def _native():
    native = getattr(_pybind.experimental, 'spline_basis', None)
    if native is None:
        raise RuntimeError(
            'spline_basis is not built for this variant. Rebuild with experimental '
            'operators enabled on a supported architecture (A2/A3 or 950).')
    return native


def spline_basis(pseudo: Tensor, kernel_size: Tensor, opened: Tensor,
                 degree: int):
    """Evaluate the spline basis and the weight index of every edge.

    Args:
        pseudo (Tensor): ``[E, D]`` float32/float16/bfloat16 NPU tensor of
            normalized coordinates in ``[0, 1]``.
        kernel_size (Tensor): ``[D]`` int64 knot counts per dimension.
        opened (Tensor): ``[D]`` uint8 open/closed flags (1 = open spline).
        degree (int): Spline degree, 1, 2 or 3.

    Returns:
        Tuple[Tensor, Tensor]: ``basis`` of shape ``[E, S]`` with the dtype of
        ``pseudo`` and ``weight_index`` of shape ``[E, S]`` with int64, where
        ``S = (degree + 1) ** D`` and ``D <= 12``, ``S <= 4096``.

    The kernel computes in FP32 and casts at the UB boundary. ``E == 0``
    returns empty tensors without a launch. Set ``SPLINE_NPU_VALIDATE_VALUES=1``
    to add the opt-in host value check of knots, flags and ``pseudo`` range.

    Example:
        >>> import torch, torch_npu
        >>> import ops_gnn.experimental as exp
        >>> pseudo = torch.rand(1024, 3, device='npu:0')
        >>> kernel_size = torch.tensor([5, 5, 5], dtype=torch.int64, device='npu:0')
        >>> opened = torch.ones(3, dtype=torch.uint8, device='npu:0')
        >>> basis, index = exp.spline_basis(pseudo, kernel_size, opened, 1)
    """
    if not pseudo.requires_grad:
        return _native()(pseudo, kernel_size, opened, degree)
    return _SplineBasis.apply(pseudo, kernel_size, opened, degree)


class _SplineBasis(torch.autograd.Function):
    """Routes the gradient of ``basis`` back to ``pseudo`` via the sibling kernel.

    ``weight_index`` is an integer lookup table, so it is marked non-differentiable
    and its incoming gradient is ignored.
    """

    @staticmethod
    def forward(ctx, pseudo, kernel_size, opened, degree):
        basis, weight_index = _native()(pseudo, kernel_size, opened, degree)
        ctx.save_for_backward(pseudo, kernel_size, opened)
        ctx.degree = degree
        ctx.mark_non_differentiable(weight_index)
        return basis, weight_index

    @staticmethod
    def backward(ctx, grad_basis, grad_weight_index):
        del grad_weight_index
        pseudo, kernel_size, opened = ctx.saved_tensors
        backward = getattr(_pybind.experimental, 'spline_basis_backward', None)
        if backward is None:
            raise RuntimeError(
                'spline_basis_backward is not built for this variant. Rebuild with '
                'experimental operators enabled on a supported architecture.')
        grad_pseudo = backward(grad_basis, pseudo, kernel_size, opened, ctx.degree)
        return grad_pseudo, None, None, None
