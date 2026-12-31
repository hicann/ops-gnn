# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``spline_basis_backward`` for the arch22 build (A2/A3)."""

import pytest
import torch

from common.spline_golden import assert_close, basis_and_index, basis_case
from common.test_spline_suite import DTYPES, load_golden

_CASES = [
    pytest.param(3, 1, 1, id="one_dim_degree1"),
    pytest.param(64, 2, 1, id="two_dims_degree1"),
    pytest.param(129, 3, 2, id="three_dims_degree2"),
    pytest.param(33, 4, 3, id="four_dims_degree3_support256"),
    pytest.param(0, 3, 2, id="empty_edges"),
]


_golden = load_golden(__file__)


class TestSplineBasisBackward:
    """``spline_basis_backward`` against the float64 derivative."""

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("edges,dims,degree", _CASES)
    def test_matches_reference(self, npu_api, dtype, edges, dims, degree):
        pseudo, kernel_size, opened = basis_case(edges, dims, degree)
        pseudo = pseudo.to(dtype)
        support = (degree + 1) ** dims
        generator = torch.Generator().manual_seed(7)
        grad_basis = torch.randn((edges, support), generator=generator,
                                 dtype=torch.float64).to(dtype)
        expected = _golden.spline_basis_backward_reference(
            grad_basis, pseudo, kernel_size, opened, degree)

        got = npu_api.experimental.spline_basis_backward(
            grad_basis.npu(), pseudo.npu(), kernel_size.npu(), opened.npu(), degree)

        assert got.dtype == dtype and got.shape == expected.shape
        assert_close(got.cpu(), expected, dtype, 'grad_pseudo')

    @pytest.mark.npu
    def test_matches_autograd_of_basis(self, npu_api):
        """Compare the standalone backward kernel to CPU autograd."""
        pseudo, kernel_size, opened = basis_case(96, 3, 2)
        pseudo = pseudo.to(torch.float32)
        pseudo_cpu = pseudo.clone().double().requires_grad_(True)
        expected_basis, _ = basis_and_index(pseudo_cpu, kernel_size, opened, 2)
        generator = torch.Generator().manual_seed(11)
        grad = torch.randn(expected_basis.shape, generator=generator, dtype=torch.float32)
        got = npu_api.experimental.spline_basis_backward(
            grad.npu(), pseudo.npu(), kernel_size.npu(), opened.npu(), 2).cpu()

        expected_basis.backward(grad.double())
        assert got.shape == (96, 3)
        difference = (got.double() - pseudo_cpu.grad).abs()
        limit = 1e-4 + 1e-2 * pseudo_cpu.grad.abs()
        assert (difference <= limit).double().mean().item() >= 0.99

    @pytest.mark.npu
    def test_transposed_pseudo(self, npu_api):
        pseudo, knots, opened = basis_case(17, 3, 2)
        pseudo = pseudo.float()
        view = pseudo.t().contiguous().npu().t()
        assert not view.is_contiguous()
        grad = torch.randn(17, 27)
        expected = _golden.spline_basis_backward_reference(grad, pseudo, knots, opened, 2)
        got = npu_api.experimental.spline_basis_backward(
            grad.npu(), view, knots.npu(), opened.npu(), 2)
        assert got.is_contiguous()
        assert_close(got.cpu(), expected, torch.float32, 'grad_pseudo')
