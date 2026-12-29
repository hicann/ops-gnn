# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``csr_is_sorted`` on the arch35 build (950, dav-3510)."""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_is_sorted_reference"]
DTYPES = (torch.int32, torch.int64)


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def op(npu_api):
    return npu_api.csr_is_sorted


def _assert_case(op, indptr, indices, dtype):
    pointer_cpu = torch.as_tensor(indptr, dtype=dtype)
    columns_cpu = torch.as_tensor(indices, dtype=dtype)
    expected = reference(pointer_cpu, columns_cpu)
    pointer = pointer_cpu.to(_device())
    columns = columns_cpu.to(_device())
    got = op(pointer, columns)
    if not isinstance(got, bool):
        raise AssertionError(f"result must be a Python bool, got {got!r}")
    if got != expected:
        raise AssertionError(f"csr_is_sorted={got}, expected {expected}")
    return got


_CASES = [
    pytest.param([0, 3, 5, 5], [0, 1, 1, 2, 3], id="sorted_with_duplicates"),
    pytest.param([0, 3, 5, 5], [0, 2, 1, 2, 3], id="descending_pair"),
    pytest.param([0, 2, 4], [1, 9, 0, 2], id="row_boundary_is_not_compared"),
    pytest.param([0], [], id="zero_rows"),
    pytest.param([0, 0, 0, 0], [], id="all_empty_rows"),
    pytest.param([0, 1], [7], id="single_entry"),
    pytest.param([0, 0, 2, 2, 5], [1, 4, 1, 2, 3], id="empty_rows_between"),
    pytest.param([0, 2, 2, 2], [0, 1], id="trailing_empty_rows"),
    pytest.param([0, 0, 2, 2, 5], [1, 4, 3, 1, 2], id="unsorted_after_empty_row"),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("indptr,indices", _CASES)
def test_contract_cases(op, dtype, indptr, indices):
    _assert_case(op, indptr, indices, dtype)


def test_large_int64_columns(op):
    big = 1 << 40
    assert _assert_case(op, [0, 3], [big, big + 1, big + 1], torch.int64) is True
    assert _assert_case(op, [0, 3], [big + 1, big, big + 1], torch.int64) is False


@pytest.mark.parametrize("dtype", DTYPES)
def test_extreme_index_values(op, dtype):
    high = (1 << 31) - 1 if dtype == torch.int32 else (1 << 62)
    assert _assert_case(op, [0, 2], [high - 1, high], dtype) is True
    assert _assert_case(op, [0, 2], [high, high - 1], dtype) is False


@pytest.mark.parametrize("dtype", DTYPES)
def test_long_row_boundaries(op, dtype):
    ramp = torch.arange(3000, dtype=dtype)
    assert _assert_case(op, [0, 3000], ramp, dtype) is True
    for position in (1024, 2500, 2998):
        bad = ramp.clone()
        bad[position] = bad[position - 1] - 1
        assert _assert_case(op, [0, 3000], bad, dtype) is False


@pytest.mark.parametrize("dtype", DTYPES)
def test_repeated_equal_columns_across_windows(op, dtype):
    duplicates = torch.full((1025,), 3, dtype=dtype)
    assert _assert_case(op, [0, 1025], duplicates, dtype) is True


@pytest.mark.parametrize("dtype", DTYPES)
def test_hot_row_edge_major_path(op, dtype):
    nnz = 5000
    columns = torch.arange(nnz, dtype=dtype)
    assert _assert_case(op, [0, nnz, nnz], columns, dtype) is True
    duplicates = torch.full((nnz,), 3, dtype=dtype)
    assert _assert_case(op, [0, nnz, nnz], duplicates, dtype) is True
    bad = columns.clone()
    bad[2500] = bad[2499] - 1
    assert _assert_case(op, [0, nnz, nnz], bad, dtype) is False


@pytest.mark.parametrize("dtype", DTYPES)
def test_edge_major_row_boundaries_and_single_bad_row(op, dtype):
    # 9 rows and 4096 entries force the edge-major path. Rows restart at 0, so a
    # cross-row comparison would wrongly report descending columns. Row 4 is
    # empty and row 2 is all duplicates.
    row_degree = 512
    num_rows = 9
    indptr = [0]
    indices = []
    for row in range(num_rows):
        if row == 4:
            indptr.append(indptr[-1])
            continue
        columns = (torch.full((row_degree,), 7, dtype=dtype) if row == 2
                   else torch.arange(row_degree, dtype=dtype))
        indices.append(columns)
        indptr.append(indptr[-1] + row_degree)
    assert _assert_case(op, indptr, torch.cat(indices), dtype) is True

    # Non-overlapping ascending row ranges isolate one internal inversion.
    indptr = [0]
    indices = []
    start = 0
    for row in range(num_rows):
        if row == 4:
            indptr.append(indptr[-1])
            continue
        indices.append(torch.arange(start, start + row_degree, dtype=dtype))
        start += row_degree
        indptr.append(indptr[-1] + row_degree)
    columns = torch.cat(indices)
    columns[2 * row_degree - 1] = 0
    assert _assert_case(op, indptr, columns, dtype) is False


@pytest.mark.parametrize("dtype", DTYPES)
def test_multi_block_first_and_last_row(op, dtype):
    num_rows = 4096
    indptr = torch.arange(0, 2 * num_rows + 1, 2, dtype=dtype)
    columns = torch.arange(2 * num_rows, dtype=dtype)
    assert _assert_case(op, indptr, columns, dtype) is True

    first_bad = columns.clone()
    first_bad[0] = 5
    first_bad[1] = 4
    assert _assert_case(op, indptr, first_bad, dtype) is False

    last_bad = columns.clone()
    last_bad[-2] = 5
    last_bad[-1] = 4
    assert _assert_case(op, indptr, last_bad, dtype) is False


@pytest.mark.parametrize("dtype", DTYPES)
def test_many_rows_row_major(op, dtype):
    num_rows = 60000
    indptr = torch.arange(0, 2 * num_rows + 1, 2, dtype=dtype)
    columns = torch.arange(2 * num_rows, dtype=dtype)
    assert _assert_case(op, indptr, columns, dtype) is True
    columns[-2] = 5
    columns[-1] = 4
    assert _assert_case(op, indptr, columns, dtype) is False


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("num_rows,avg_degree,seed",
                         [(64, 3, 0), (1000, 8, 1), (37, 5, 2)])
def test_random_graph(op, dtype, num_rows, avg_degree, seed):
    generator = torch.Generator().manual_seed(seed)
    degrees = torch.randint(0, 2 * avg_degree + 1, (num_rows,),
                            generator=generator, dtype=torch.int64)
    indptr = torch.cat([torch.zeros(1, dtype=torch.int64), degrees.cumsum(0)])
    nnz = int(indptr[-1])
    columns = torch.randint(0, 4096, (nnz,), generator=generator,
                            dtype=torch.int64).to(dtype)
    _assert_case(op, indptr.to(dtype), columns, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_inputs_are_not_modified(op, dtype):
    dev = _device()
    pointer = torch.tensor([0, 3, 5], dtype=dtype, device=dev)
    columns = torch.tensor([1, 2, 2, 0, 4], dtype=dtype, device=dev)
    pointer_before = pointer.clone().cpu()
    columns_before = columns.clone().cpu()
    result = op(pointer, columns)
    assert result == reference(pointer_before, columns_before)
    assert torch.equal(pointer.cpu(), pointer_before)
    assert torch.equal(columns.cpu(), columns_before)


@pytest.mark.parametrize("dtype", DTYPES)
def test_non_contiguous_inputs(op, dtype):
    dev = _device()
    pointer_base = torch.tensor([0, -1, 3, -1, 5, -1], dtype=dtype, device=dev)
    columns_base = torch.tensor([1, -1, 2, -1, 2, -1, 0, -1, 4, -1],
                                 dtype=dtype, device=dev)
    pointer = pointer_base[::2]
    columns = columns_base[::2]
    if pointer.is_contiguous() or columns.is_contiguous():
        raise AssertionError("expected non-contiguous inputs")
    got = op(pointer, columns)
    assert got is True

    descending_base = torch.tensor([4, -1, 2, -1, 2, -1, 0, -1, 4, -1],
                                    dtype=dtype, device=dev)
    descending = descending_base[::2]
    if descending.is_contiguous():
        raise AssertionError("expected a non-contiguous descending view")
    got = op(pointer, descending)
    assert got is False


def test_repeated_calls_are_stable(op):
    pointer = torch.tensor([0, 3, 5], dtype=torch.int64, device=_device())
    columns = torch.tensor([1, 2, 2, 0, 4], dtype=torch.int64, device=_device())
    assert op(pointer, columns) is True
    assert op(pointer, columns) is True


def test_pybind_direct(npu_api):
    from ops_gnn import _pybind
    dev = _device()
    pointer = torch.tensor([0, 3, 5], dtype=torch.int64, device=dev)
    columns = torch.tensor([1, 2, 2, 0, 4], dtype=torch.int64, device=dev)
    assert _pybind.csr_is_sorted(pointer, columns) is True

    with pytest.raises(RuntimeError, match="start at 0"):
        _pybind.csr_is_sorted(
            torch.tensor([1, 2], dtype=torch.int64, device=dev),
            torch.tensor([0], dtype=torch.int64, device=dev))


@pytest.mark.parametrize("indptr,indices,message", [
    ([1, 2], [0], "start at 0"),
    ([0, 2], [0], "end at indices.numel"),
    ([0, 2, 1, 3], [0, 1, 2], "non-decreasing"),
    ([0, -1, 2], [0, 1], "non-decreasing"),
    ([1, 1], [], "start at 0"),
    ([0, 1], [], "end at indices.numel"),
    ([0], [0], "end at indices.numel"),
])
def test_rejects_malformed_metadata(op, indptr, indices, message):
    dev = _device()
    pointer = torch.tensor(indptr, dtype=torch.int64, device=dev)
    columns = torch.tensor(indices, dtype=torch.int64, device=dev)
    with pytest.raises(RuntimeError, match=message):
        op(pointer, columns)


def test_rejects_non_tensor(op):
    with pytest.raises(TypeError, match="torch.Tensor"):
        op([0, 1], torch.tensor([0], device=_device()))


def test_rejects_rank(op):
    dev = _device()
    pointer = torch.tensor([[0, 1]], dtype=torch.int64, device=dev)
    columns = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(ValueError, match="1-D"):
        op(pointer, columns)


def test_rejects_float_dtype(op):
    dev = _device()
    pointer = torch.tensor([0, 1], dtype=torch.float32, device=dev)
    columns = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(TypeError, match="int32 or int64"):
        op(pointer, columns)


def test_rejects_mixed_index_dtype(op):
    dev = _device()
    pointer = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    columns = torch.tensor([0], dtype=torch.int64, device=dev)
    with pytest.raises(TypeError, match="dtype must match"):
        op(pointer, columns)


def test_rejects_device_mismatch(op):
    dev = _device()
    pointer = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    columns = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(ValueError, match="same device"):
        op(pointer, columns)


def test_rejects_cpu_tensors(op):
    pointer = torch.tensor([0, 1], dtype=torch.int64)
    columns = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="Ascend NPU"):
        op(pointer, columns)


def test_rejects_empty_indptr(op):
    dev = _device()
    pointer = torch.empty(0, dtype=torch.int64, device=dev)
    columns = torch.empty(0, dtype=torch.int64, device=dev)
    with pytest.raises(ValueError, match="at least one boundary"):
        op(pointer, columns)
