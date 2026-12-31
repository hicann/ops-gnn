# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Gradient of the spline basis with respect to pseudo."""

from ops_gnn import _pybind

from ops_gnn.typing import Tensor


def _native():
    native = getattr(_pybind.experimental, 'spline_basis_backward', None)
    if native is None:
        raise RuntimeError(
            'spline_basis_backward is not built for this variant. Rebuild with '
            'experimental operators enabled on a supported architecture.')
    return native


def spline_basis_backward(grad_basis: Tensor, pseudo: Tensor, kernel_size: Tensor,
                          opened: Tensor, degree: int):
    """Propagate ``grad_basis`` back through the spline basis to ``pseudo``.

    Args:
        grad_basis (Tensor): ``[E, S]`` gradient of the forward basis output.
        pseudo (Tensor): ``[E, D]`` forward input, same dtype and device.
        kernel_size (Tensor): ``[D]`` int64 knot counts.
        opened (Tensor): ``[D]`` uint8 open/closed flags.
        degree (int): Spline degree, 1, 2 or 3.

    Returns:
        Tensor: ``grad_pseudo`` of shape ``[E, D]`` with the dtype of ``pseudo``.

    The kernel differentiates the same polynomial and folds the second knot
    term when the fractional coordinate is exactly 1, in FP32.
    """
    return _native()(grad_basis, pseudo, kernel_size, opened, degree)
