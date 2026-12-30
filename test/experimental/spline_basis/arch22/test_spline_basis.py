# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``spline_basis`` for the arch22 build (A2/A3, dav-2201).

Every case compares against the float64 CPU reference in ``golden.py``: the
weight index must be bit-exact, the basis values follow the mixed tolerance of
the output dtype (99% of elements).
"""

import pytest
import torch

from common.spline_golden import assert_close, basis_and_index, basis_case
from common.test_spline_suite import DTYPES

_CASES = [
    pytest.param(1, 1, 1, id="single_edge_one_dim"),
    pytest.param(7, 1, 1, id="one_dim_degree1"),
    pytest.param(64, 2, 1, id="two_dims_degree1"),
    pytest.param(129, 3, 2, id="three_dims_degree2"),
    pytest.param(33, 4, 3, id="four_dims_degree3_support256"),
    pytest.param(0, 3, 2, id="empty_edges"),
    pytest.param(1024, 3, 1, id="many_edges"),
    pytest.param(5, 4, 2, id="small_edges"),
]


class TestSplineBasis:
    """``spline_basis`` forward against the float64 polynomial reference."""

    @pytest.mark.npu
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("edges,dims,degree", _CASES)
    def test_matches_reference(self, npu_api, dtype, edges, dims, degree):
        pseudo, kernel_size, opened = basis_case(edges, dims, degree)
        pseudo = pseudo.to(dtype)
        expected_basis, expected_index = basis_and_index(
            pseudo, kernel_size, opened, degree)

        basis, index = npu_api.experimental.spline_basis(
            pseudo.npu(), kernel_size.npu(), opened.npu(), degree)

        assert basis.dtype == dtype and basis.device.type == 'npu'
        assert index.dtype == torch.int64
        assert basis.shape == expected_basis.shape
        assert index.shape == expected_index.shape
        assert torch.equal(index.cpu(), expected_index), 'weight index must be exact'
        assert_close(basis.cpu(), expected_basis, dtype, 'basis')

    @pytest.mark.npu
    def test_non_contiguous_inputs(self, npu_api):
        pseudo, kernel_size, opened = basis_case(17, 3, 2)
        pseudo = pseudo.to(torch.float32)
        expected_basis, expected_index = basis_and_index(
            pseudo, kernel_size, opened, 2)

        # A strided view whose storage is twice as wide: some torch_npu
        # releases materialise `.npu().t()` into a contiguous buffer, so the
        # interleaved slice keeps the contract test independent of that.
        interleaved = pseudo.repeat_interleave(2, dim=1).npu()[:, ::2]
        assert interleaved.shape == pseudo.shape
        assert not interleaved.is_contiguous()
        transposed = interleaved
        basis, index = npu_api.experimental.spline_basis(
            transposed, kernel_size.npu(), opened.npu(), 2)
        torch.testing.assert_close(index.cpu(), expected_index, rtol=0, atol=0)
        assert_close(basis.cpu(), expected_basis, torch.float32, 'basis')

    @pytest.mark.npu
    def test_rejects_cpu_tensor(self, npu_api):
        pseudo, kernel_size, opened = basis_case(4, 2, 1)
        with pytest.raises(RuntimeError):
            npu_api.experimental.spline_basis(
                pseudo.to(torch.float32), kernel_size, opened, 1)

    @pytest.mark.npu
    def test_rejects_bad_degree(self, npu_api):
        pseudo, kernel_size, opened = basis_case(4, 2, 1)
        with pytest.raises(RuntimeError):
            npu_api.experimental.spline_basis(
                pseudo.to(torch.float32).npu(), kernel_size.npu(), opened.npu(), 4)

    @pytest.mark.npu
    def test_rejects_mismatched_dims(self, npu_api):
        pseudo, kernel_size, opened = basis_case(4, 3, 1)
        with pytest.raises(RuntimeError):
            npu_api.experimental.spline_basis(
                pseudo.to(torch.float32).npu(), kernel_size[:2].npu(), opened.npu(), 1)

    @pytest.mark.npu
    def test_rejects_unsupported_dtype(self, npu_api):
        pseudo, kernel_size, opened = basis_case(4, 2, 1)
        with pytest.raises(RuntimeError):
            npu_api.experimental.spline_basis(
                pseudo.to(torch.int32).npu(), kernel_size.npu(), opened.npu(), 1)

    @pytest.mark.npu
    def test_large_open_knot(self, npu_api):
        # The scale is (2**24 + 1) - 2 before conversion to float32.
        basis, index = npu_api.experimental.spline_basis(
            torch.tensor([[0.5]]).npu(), torch.tensor([2**24 + 1]).npu(),
            torch.ones(1, dtype=torch.uint8).npu(), 2)
        assert torch.equal(index.cpu(), torch.tensor([[8388607, 8388608, 8388609]]))
        assert torch.equal(basis.cpu(), torch.tensor([[0.125, 0.75, 0.125]]))
