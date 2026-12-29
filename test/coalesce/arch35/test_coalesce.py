# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``coalesce`` for the arch35 build (950, dav-3510).

The cases and the float64 reference are architecture independent, so the arch22
module holds the one implementation of them and this module only re-binds the
suite for the 950 build; a second copy would let the two platforms drift apart.
The long-group and all-duplicate cases run here as well: the 950 gives one
output element to one thread, and the segment it reduces is the same.
"""

import runpy
from pathlib import Path

import pytest
import torch

_SHARED = runpy.run_path(str(Path(__file__).resolve().parents[1] / "arch22" / "test_coalesce.py"))

# Every case is a module-level function, so the suite is rebound by name. The
# functions keep the arch22 module globals (helpers and tolerances) they were
# defined with; only their collection happens under this module. The coalesce
# fixture is rebound as well: it returns the operator entry point, while the
# shared conftest fixture returns the package.
globals().update({
    name: value for name, value in _SHARED.items()
    if name.startswith("test_") or name == "npu_api"
})


@pytest.mark.parametrize("reduce", ("sum", "mean"))
@pytest.mark.parametrize("count", (3, 8192))
def test_cancellation_in_duplicate_group(npu_api, reduce, count):
    # Small contributions between cancelling large terms must survive.
    edges = torch.zeros((2, count), dtype=torch.int64, device="npu")
    attr = torch.ones((count, 5), dtype=torch.float32)
    attr[0] = torch.tensor([1e8, 1, float("inf"), -float("inf"), float("inf")])
    attr[1, 1] = 1e8
    attr[-1, :2] = -1e8
    attr[-1, 4] = -float("inf")
    _, actual = npu_api(edges, attr.npu(), num_nodes=1, reduce=reduce, is_sorted=True)
    expected = attr.double().sum(0, keepdim=True)
    if reduce == "mean":
        expected = expected / count
    torch.testing.assert_close(actual.cpu(), expected.float(), equal_nan=True)


@pytest.mark.parametrize("reduce", ("sum", "mean"))
@pytest.mark.parametrize("count", (2, 3))
def test_finite_overflow_in_duplicate_group(npu_api, reduce, count):
    maximum = torch.finfo(torch.float32).max
    edges = torch.zeros((2, count), dtype=torch.int64, device="npu")
    attr = torch.tensor([
        [maximum, -maximum, maximum, maximum, maximum],
        [maximum, -maximum, maximum, maximum, maximum],
        [-maximum, maximum, float("-inf"), float("inf"), float("nan")],
    ], dtype=torch.float32)[:count]
    _, actual = npu_api(edges, attr.npu(), num_nodes=1, reduce=reduce, is_sorted=True)
    expected = attr.double().sum(0, keepdim=True)
    if reduce == "mean":
        expected = expected / count
    torch.testing.assert_close(actual.cpu(), expected.float(), equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("reduce", ("sum", "mean"))
def test_overflow_retry_keeps_cancellation_residual(npu_api, reduce):
    maximum = torch.finfo(torch.float32).max
    edges = torch.zeros((2, 5), dtype=torch.int64, device="npu")
    attr = torch.tensor([maximum, maximum, 1.0, -maximum, -maximum], dtype=torch.float32)
    _, actual = npu_api(edges, attr[:, None].npu(), num_nodes=1, reduce=reduce, is_sorted=True)
    # Even a plain FP64 reduction would lose the 1 between the large terms.
    expected = torch.tensor([[1.0 if reduce == "sum" else 0.2]], dtype=torch.float32)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_overflow_retry_keeps_smallest_subnormal(npu_api):
    maximum = torch.finfo(torch.float32).max
    tiny = 2.0 ** -149
    edges = torch.zeros((2, 5), dtype=torch.int64, device="npu")
    attr = torch.tensor([maximum, maximum, tiny, -maximum, -maximum], dtype=torch.float32)
    _, actual = npu_api(edges, attr[:, None].npu(), num_nodes=1, reduce="sum", is_sorted=True)
    assert actual.cpu().item() == tiny


def test_overflow_retry_rounds_subnormal_mean(npu_api):
    maximum = torch.finfo(torch.float32).max
    normal_min = torch.finfo(torch.float32).tiny
    tiny = 2.0 ** -149
    edges = torch.zeros((2, 6), dtype=torch.int64, device="npu")
    attr = torch.tensor([maximum, maximum, -maximum, -maximum,
                         32 * normal_min, -32 * normal_min + 16 * tiny], dtype=torch.float32)
    _, actual = npu_api(edges, attr[:, None].npu(), num_nodes=1, reduce="mean", is_sorted=True)
    assert actual.cpu().item() == 3 * tiny
