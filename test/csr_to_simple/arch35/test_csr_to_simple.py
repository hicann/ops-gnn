# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``csr_to_simple`` on the arch35 build (950, dav-3510)."""

import os
import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(Path(__file__).with_name("golden.py"))
reference = _GOLDEN["csr_to_simple_reference"]

_NAMES = ("out_indptr", "out_indices", "count", "edge_map")


def _device() -> torch.device:
    return torch.device(f"npu:{int(os.environ.get('NPU_DEVICE_ID', '0'))}")


@pytest.fixture(autouse=True)
def _drain_device():
    yield
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


@pytest.fixture(scope="module")
def op(npu_api):
    return npu_api.csr_to_simple


def _cpu_inputs(indptr, indices, data, dtype):
    pointer = torch.tensor(indptr, dtype=dtype)
    columns = torch.tensor(indices, dtype=dtype)
    values = None if data is None else torch.tensor(data, dtype=dtype)
    return pointer, columns, values


def _assert_outputs(got, want, dtype):
    if len(got) != 4:
        raise AssertionError(f"expected 4 outputs, got {len(got)}")
    for name, value, expected in zip(_NAMES, got, want):
        if value.device.type != "npu":
            raise AssertionError(f"{name}: expected an NPU tensor, got {value.device}")
        if value.dtype != dtype:
            raise AssertionError(f"{name}: dtype {value.dtype} != {dtype}")
        if tuple(value.shape) != tuple(expected.shape):
            raise AssertionError(
                f"{name}: shape {tuple(value.shape)} != {tuple(expected.shape)}")
        if not torch.equal(value.cpu(), expected):
            raise AssertionError(
                f"{name}: got {value.cpu().tolist()} != {expected.tolist()}")


def _run(op, dtype, indptr, indices, data=None, is_sorted=False):
    pointer, columns, values = _cpu_inputs(indptr, indices, data, dtype)
    want = reference(pointer, columns, values, is_sorted)
    dev = _device()
    got = op(
        pointer.to(dev),
        columns.to(dev),
        None if values is None else values.to(dev),
        is_sorted,
    )
    _assert_outputs(got, want, dtype)
    return got


_CASES = [
    pytest.param([0, 2, 5], [1, 1, 0, 0, 2], None, True, id="sorted_duplicates"),
    pytest.param([0, 2, 5], [1, 1, 0, 0, 2], None, False, id="already_sorted_unsorted_path"),
    pytest.param([0, 0, 2, 6, 16, 20],
                 [0, 3, 0, 1, 2, 3, 0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 0, 0, 3, 3],
                 None, True, id="dgl_sorted_case"),
    pytest.param([0, 1, 3], [2, 0, 2], None, False, id="unsorted_two_rows"),
    pytest.param([0, 0, 3, 3, 5], [2, 0, 2, 0, 2], None, False, id="empty_rows_and_tail"),
    pytest.param([0], [], None, False, id="zero_rows"),
    pytest.param([0, 0, 0], [], None, True, id="all_rows_empty"),
    pytest.param([0, 1], [5], None, True, id="single_edge"),
    pytest.param([0, 3, 6], [0, 0, 2, 1, 1, 1], [5, 0, 3, 1, 4, 2], True,
                 id="sorted_data_permutation"),
    pytest.param([0, 3, 6], [2, 0, 0, 1, 2, 1], [5, 0, 3, 1, 4, 2], False,
                 id="unsorted_data_permutation"),
]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("indptr,indices,data,is_sorted", _CASES)
def test_matches_reference(op, dtype, indptr, indices, data, is_sorted):
    _run(op, dtype, indptr, indices, data, is_sorted)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_dgl_unsorted_vector(op, dtype):
    pointer = torch.tensor([0, 0, 2, 6, 16, 20], dtype=dtype, device=_device())
    columns = torch.tensor(
        [0, 3, 0, 1, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 3, 0, 3],
        dtype=dtype, device=_device())
    want = (
        torch.tensor([0, 0, 2, 6, 10, 12], dtype=dtype),
        torch.tensor([0, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 3], dtype=dtype),
        torch.tensor([1, 1, 1, 1, 1, 1, 3, 2, 2, 3, 2, 2], dtype=dtype),
        torch.tensor([0, 1, 2, 3, 4, 5, 9, 6, 6, 7, 7, 8, 8, 9, 9, 6, 10, 11,
                      10, 11], dtype=dtype),
    )
    _assert_outputs(op(pointer, columns, None, False), want, dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_long_row_duplicates(op, dtype):
    _run(op, dtype, [0, 1025], [0] * 1025, is_sorted=True)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_long_row_groups_across_window(op, dtype):
    indices = [0] * 1023 + [1] * 2 + [2] * 1025
    got = _run(op, dtype, [0, len(indices)], indices, is_sorted=True)
    if got[2].cpu().tolist() != [1023, 2, 1025]:
        raise AssertionError("long row counts are wrong")
    if got[1].cpu().tolist() != [0, 1, 2]:
        raise AssertionError("long row unique columns are wrong")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_long_unsorted_row(op, dtype):
    indices = [2] * 1025 + [0] * 1023 + [1] * 2
    got = _run(op, dtype, [0, len(indices)], indices, is_sorted=False)
    if got[1].cpu().tolist() != [0, 1, 2]:
        raise AssertionError("unsorted long row was not sorted")
    if got[2].cpu().tolist() != [1023, 2, 1025]:
        raise AssertionError("unsorted long row counts are wrong")


def test_is_sorted_true_trusts_input(op):
    # The row is not sorted, so the trusted path must keep two adjacent groups
    # instead of reordering. The reference mirrors that contract.
    _run(op, torch.int64, [0, 2], [1, 0], is_sorted=True)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_non_contiguous_inputs(op, dtype):
    pointer_values = [0, 2, 5]
    index_values = [1, 1, 0, 0, 2]
    data_values = [0, 2, 1, 3, 4]
    pointer = _strided(pointer_values, dtype)
    columns = _strided(index_values, dtype)
    values = _strided(data_values, dtype)
    if pointer.is_contiguous() or columns.is_contiguous() or values.is_contiguous():
        raise AssertionError("expected non-contiguous NPU views")
    pointer_cpu = torch.tensor(pointer_values, dtype=dtype)
    columns_cpu = torch.tensor(index_values, dtype=dtype)
    values_cpu = torch.tensor(data_values, dtype=dtype)
    want = reference(pointer_cpu, columns_cpu, values_cpu, False)
    got = op(pointer, columns, values, False)
    _assert_outputs(got, want, dtype)


def _strided(values, dtype):
    cpu = torch.tensor(values, dtype=dtype)
    base = torch.zeros(2 * len(values), dtype=dtype, device=_device())
    view = base[::2]
    view.copy_(cpu.to(_device()))
    return view


def test_inputs_not_modified(op):
    pointer, columns, values = _cpu_inputs(
        [0, 3, 6], [2, 0, 0, 1, 2, 1], [5, 0, 3, 1, 4, 2], torch.int64)
    dev = _device()
    pointer_npu = pointer.to(dev)
    columns_npu = columns.to(dev)
    values_npu = values.to(dev)
    op(pointer_npu, columns_npu, values_npu, False)
    if not torch.equal(pointer_npu.cpu(), pointer):
        raise AssertionError("indptr was modified")
    if not torch.equal(columns_npu.cpu(), columns):
        raise AssertionError("indices were modified")
    if not torch.equal(values_npu.cpu(), values):
        raise AssertionError("data was modified")


def test_output_properties(op):
    pointer = torch.tensor([0, 3, 6], dtype=torch.int64, device=_device())
    columns = torch.tensor([0, 0, 2, 1, 1, 1], dtype=torch.int64, device=_device())
    values = torch.tensor([5, 0, 3, 1, 4, 2], dtype=torch.int64, device=_device())
    out_indptr, out_indices, count, edge_map = op(pointer, columns, values, True)
    if tuple(out_indptr.shape) != (3,):
        raise AssertionError("out_indptr shape is wrong")
    if tuple(out_indices.shape) != (3,) or tuple(count.shape) != (3,):
        raise AssertionError("output edge shapes are wrong")
    if tuple(edge_map.shape) != (6,):
        raise AssertionError("edge_map shape is wrong")
    if out_indices.cpu().tolist() != [0, 2, 1]:
        raise AssertionError("out_indices are not row-sorted")
    if count.cpu().tolist() != [2, 1, 3]:
        raise AssertionError("count is wrong")
    if edge_map.cpu().tolist() != [0, 2, 2, 1, 2, 0]:
        raise AssertionError("edge_map is not indexed by original edge id")


def test_empty_with_empty_data(op):
    _run(op, torch.int64, [0], [], [], is_sorted=False)
    _run(op, torch.int64, [0, 0, 0], [], [], is_sorted=True)


def test_format_errors(op):
    pointer = torch.tensor([0, 1], dtype=torch.int64, device=_device())
    columns = torch.tensor([0], dtype=torch.int64, device=_device())
    with pytest.raises(TypeError):
        op(pointer, columns, is_sorted=1)
    with pytest.raises(TypeError):
        op(pointer.int(), columns)
    with pytest.raises(TypeError):
        op(pointer, columns, torch.tensor([0], dtype=torch.int32, device=_device()))
    with pytest.raises(ValueError):
        op(pointer.unsqueeze(0), columns)
    with pytest.raises(ValueError):
        op(pointer, columns.unsqueeze(0))
    with pytest.raises(ValueError):
        op(pointer, columns, torch.tensor([0, 1], dtype=torch.int64, device=_device()))
    with pytest.raises(ValueError):
        op(torch.empty(0, dtype=torch.int64, device=_device()), columns)
    with pytest.raises(RuntimeError):
        op(pointer.cpu(), columns.cpu())
    with pytest.raises(ValueError):
        op(pointer.cpu(), columns)


@pytest.mark.parametrize("indptr,indices", [
    ([1, 2], [0]),
    ([0, 1], [0, 1]),
    ([0, 2, 1], [0]),
    ([0, 1, 2], [0]),
])
def test_bad_indptr(op, indptr, indices):
    with pytest.raises(RuntimeError):
        op(torch.tensor(indptr, dtype=torch.int64, device=_device()),
           torch.tensor(indices, dtype=torch.int64, device=_device()))


def test_bad_columns(op):
    pointer = torch.tensor([0, 2], dtype=torch.int64, device=_device())
    with pytest.raises(RuntimeError):
        op(pointer, torch.tensor([-1, 0], dtype=torch.int64, device=_device()))
    with pytest.raises(RuntimeError):
        op(pointer, torch.tensor([2**31 - 1, 0], dtype=torch.int64, device=_device()))


@pytest.mark.parametrize("data", [
    [0, 0, 1],
    [0, 1, 3],
    [-1, 0, 1],
])
def test_data_must_be_permutation(op, data):
    pointer = torch.tensor([0, 3], dtype=torch.int64, device=_device())
    columns = torch.tensor([0, 0, 1], dtype=torch.int64, device=_device())
    values = torch.tensor(data, dtype=torch.int64, device=_device())
    with pytest.raises(RuntimeError):
        op(pointer, columns, values, True)


def test_empty_with_nonempty_data_is_rejected(op):
    pointer = torch.tensor([0, 0], dtype=torch.int64, device=_device())
    columns = torch.empty(0, dtype=torch.int64, device=_device())
    values = torch.tensor([0], dtype=torch.int64, device=_device())
    with pytest.raises(ValueError):
        op(pointer, columns, values, True)


def test_current_npu_stream(op):
    stream = torch.npu.Stream()
    pointer = torch.tensor([0, 2, 5], dtype=torch.int64, device=_device())
    columns = torch.tensor([1, 1, 0, 0, 2], dtype=torch.int64, device=_device())
    want = reference(
        torch.tensor([0, 2, 5], dtype=torch.int64),
        torch.tensor([1, 1, 0, 0, 2], dtype=torch.int64),
        None,
        False)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        got = op(pointer, columns, None, False)
    torch.npu.current_stream().wait_stream(stream)
    _assert_outputs(got, want, torch.int64)
