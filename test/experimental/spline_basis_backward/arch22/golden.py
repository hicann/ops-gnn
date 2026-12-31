# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU golden of ``spline_basis_backward`` (evaluated in float64).

The per-dimension expansion, its derivative and the weight-index arithmetic are
shared with the forward operator in ``common.spline_golden``; the product rule
over the dimensions is what this gradient adds.
"""

import torch

from common.spline_golden import expansion, expansion_derivative, k_mod


def spline_basis_backward_reference(grad_basis, pseudo, kernel_size, opened, degree):
    """Gradient with respect to pseudo, mirroring csrc/cpu/basis_cpu.cpp."""
    grad_basis = grad_basis.double()
    pseudo = pseudo.double()
    kernel_size = kernel_size.to(torch.int64)
    opened = opened.to(torch.int64)
    support = grad_basis.shape[1]
    scale = (kernel_size - degree * opened).double()
    u = pseudo * scale.unsqueeze(0)
    frac = u - torch.floor(u)

    grad = torch.zeros_like(pseudo)
    for d in range(pseudo.shape[1]):
        modes = k_mod(support, d, degree)
        term = expansion_derivative(frac[:, d].unsqueeze(1), modes.unsqueeze(0), degree)
        for other in range(pseudo.shape[1]):
            if other == d:
                continue
            other_modes = k_mod(support, other, degree)
            term = term * expansion(frac[:, other].unsqueeze(1), other_modes.unsqueeze(0), degree)
        grad[:, d] = (term * grad_basis).sum(dim=1) * scale[d]
    return grad
