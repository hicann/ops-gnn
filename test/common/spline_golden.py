# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent PyTorch reference of the experimental spline operators.

Everything here runs on CPU in float64, so the reference is not affected by the
source dtype rounding, and it imports neither ``ops_gnn`` nor ``torch_npu``.

The six operators form two families, and each family shares one contract:

* ``spline_basis`` and ``spline_basis_backward`` expand the B-spline polynomial
  from ``pseudo``/``kernel_size``/``opened``. The expansion and the weight-index
  arithmetic are the same product over dimensions, so ``basis_and_index``
  evaluates them once for the forward and the gradient reuses the two
  per-dimension helpers.
* ``spline_weighting`` and its three gradients all contract ``weight`` against a
  weight index; they differ only in the einsum, so each operator keeps its own
  three-line reference and calls ``weighting_case`` for the inputs.

The tolerances follow the CANN mixed precision standard: the comparison passes
when 99% of the elements fall inside ``atol + rtol * |expected|``.
"""

import torch

_TOLERANCE = {torch.float32: (2.0 ** -13, 1e-2), torch.float16: (2.0 ** -10, 0.1),
              torch.bfloat16: (2.0 ** -7, 0.1)}

# Fraction of the elements that must fall inside the mixed tolerance.
_REQUIRED_RATIO = 0.99


def tolerance(dtype):
    """(atol, rtol) of the CANN mixed tolerance standard for the output dtype."""
    return _TOLERANCE[dtype]


def check(condition, message):
    """Fail a case without the ``assert`` statement (code-check rule G.ERR.03)."""
    if not condition:
        raise AssertionError(message)


def assert_close(got, expected, dtype, label, ratio=_REQUIRED_RATIO):
    """Compare against a float64 reference with the mixed tolerance of ``dtype``."""
    atol, rtol = tolerance(dtype)
    difference = (got.double() - expected.double()).abs()
    limit = atol + rtol * expected.double().abs()
    inside = (difference <= limit).double().mean().item() if expected.numel() else 1.0
    check(inside >= ratio, f'{label}: {inside:.4f} of elements inside the tolerance')
    check(bool(torch.isfinite(got).all()), f'{label}: non-finite value in the output')


def expansion(v, modes, degree):
    """B-spline value of one dimension, vectorized over the support axis."""
    if degree == 1:
        return 1.0 - v - modes + 2.0 * v * modes
    if degree == 2:
        return torch.where(
            modes == 0, 0.5 * v * v - v + 0.5,
            torch.where(modes == 1, -v * v + v + 0.5, 0.5 * v * v))
    left = (1.0 - v) ** 3 / 6.0
    middle = (3.0 * v ** 3 - 6.0 * v * v + 4.0) / 6.0
    third = (-3.0 * v ** 3 + 3.0 * v * v + 3.0 * v + 1.0) / 6.0
    return torch.where(modes == 0, left,
                       torch.where(modes == 1, middle,
                                   torch.where(modes == 2, third, v ** 3 / 6.0)))


def expansion_derivative(v, modes, degree):
    """Derivative of :func:`expansion` with respect to ``v``."""
    if degree == 1:
        return 2.0 * modes - 1.0
    if degree == 2:
        return torch.where(modes == 0, v - 1.0,
                           torch.where(modes == 1, -2.0 * v + 1.0, v))
    left = (-v * v + 2.0 * v - 1.0) / 2.0
    middle = (3.0 * v * v - 4.0 * v) / 2.0
    third = (-3.0 * v * v + 2.0 * v + 1.0) / 2.0
    return torch.where(modes == 0, left,
                       torch.where(modes == 1, middle,
                                   torch.where(modes == 2, third, v * v / 2.0)))


def k_mod(support, dim, degree):
    """``(s / (degree + 1) ** dim) % (degree + 1)`` over the support axis."""
    return (torch.arange(support, dtype=torch.int64) // (degree + 1) ** dim) % (degree + 1)


def basis_and_index(pseudo, kernel_size, opened, degree):
    """Basis values and weight indices in float64, mirroring csrc/cpu/basis_cpu.cpp."""
    pseudo = pseudo.double()
    kernel_size = kernel_size.to(torch.int64)
    opened = opened.to(torch.int64)
    edges, dims = pseudo.shape
    support = (degree + 1) ** dims
    scale = (kernel_size - degree * opened).double()
    u = pseudo * scale.unsqueeze(0)
    floor = torch.floor(u)
    frac = u - floor

    basis = torch.ones((edges, support), dtype=torch.float64)
    index = torch.zeros((edges, support), dtype=torch.int64)
    stride = 1
    for d in range(dims):
        modes = k_mod(support, d, degree)
        basis = basis * expansion(frac[:, d].unsqueeze(1), modes.unsqueeze(0), degree)
        index = index + ((floor[:, d].to(torch.int64).unsqueeze(1) + modes) %
                         int(kernel_size[d])) * stride
        stride *= int(kernel_size[d])
    return basis, index


def basis_case(edges, dims, degree, seed=0):
    """Random valid ``(pseudo, kernel_size, opened)`` for the basis family."""
    generator = torch.Generator().manual_seed(seed)
    kernel_size = torch.randint(2, 6, (dims,), generator=generator, dtype=torch.int64)
    opened = torch.randint(0, 2, (dims,), generator=generator, dtype=torch.uint8)
    kernel_size = torch.maximum(kernel_size, degree * opened.long() + 1)
    pseudo = torch.rand((edges, dims), generator=generator, dtype=torch.float64)
    return pseudo, kernel_size, opened


def contract(equation, weight, weight_index, operands, at):
    """Contract ``weight[index]`` into ``operands`` in float64.

    The forward and its three gradients differ only in the einsum subscripts and
    in where the selected weight rows enter the operand list, so they share the
    row selection and the float64 widening.
    """
    widened = [operand.double() for operand in operands]
    widened.insert(at, weight.double()[weight_index.to(torch.int64)])
    return torch.einsum(equation, *widened)


def weighting_case(edges, inputs, outputs, support, kernels, seed=0, dtype=torch.float64):
    """Random inputs of the weighting family, with indices confined to ``[0, K)``."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.rand((edges, inputs), generator=generator, dtype=torch.float64)
    weight = torch.rand((kernels, inputs, outputs), generator=generator, dtype=torch.float64)
    basis = torch.rand((edges, support), generator=generator, dtype=torch.float64)
    index = torch.randint(0, kernels, (edges, support), generator=generator, dtype=torch.int64)
    return (x.to(dtype), weight.to(dtype), basis.to(dtype), index)
