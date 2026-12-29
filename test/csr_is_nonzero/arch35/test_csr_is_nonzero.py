# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``csr_is_nonzero`` on the arch35 build (950, dav-3510)."""

import runpy
from pathlib import Path

import pytest
import torch

_GOLDEN = runpy.run_path(str(Path(__file__).with_name("golden.py")))
cpu_reference = _GOLDEN["csr_is_nonzero_reference"]
scalar_reference = _GOLDEN["csr_is_nonzero_scalar_reference"]

INDEX_DTYPES = (torch.int32, torch.int64)


def _as_cpu(value, dtype):
    if torch.is_tensor(value):
        return value.to(dtype)
    return torch.tensor(value, dtype=dtype)


def _assert_exact(actual, expected):
    assert actual.device.type == "npu", f"unexpected device {actual.device}"
    assert actual.dtype == expected.dtype, f"dtype {actual.dtype} != {expected.dtype}"
    assert actual.shape == expected.shape, f"shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _run_batch(api, indptr, indices, rows, cols, dtype=torch.int64):
    indptr_cpu = _as_cpu(indptr, dtype)
    indices_cpu = _as_cpu(indices, dtype)
    rows_cpu = _as_cpu(rows, dtype)
    cols_cpu = _as_cpu(cols, dtype)
    expected = cpu_reference(indptr_cpu, indices_cpu, rows_cpu, cols_cpu)
    actual = api.csr_is_nonzero(
        indptr_cpu.npu(), indices_cpu.npu(), rows_cpu.npu(), cols_cpu.npu()
    )
    _assert_exact(actual, expected)
    return actual


def _valid_npu_csr(dtype):
    indptr = torch.tensor([0, 2, 3], dtype=dtype, device="npu")
    indices = torch.tensor([1, 2, 0], dtype=dtype, device="npu")
    return indptr, indices


def _npu_queries(dtype):
    rows = torch.tensor([0, 0, 1], dtype=dtype, device="npu")
    cols = torch.tensor([2, 1, 0], dtype=dtype, device="npu")
    return rows, cols


def _npu_noncontiguous(values, dtype):
    cpu = torch.tensor(values, dtype=dtype)
    stacked = torch.stack((cpu, cpu), dim=1).npu()
    return stacked[:, 0]


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_basic_hit_miss(npu_api, dtype):
    _run_batch(npu_api, [0, 3, 5, 5], [1, 2, 4, 0, 3], [0, 0, 2], [2, 3, 0], dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_row_broadcast(npu_api, dtype):
    _run_batch(npu_api, [0, 3, 5, 5], [1, 2, 4, 0, 3], [0], [0, 1, 2, 3, 4, 5], dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_col_broadcast(npu_api, dtype):
    _run_batch(npu_api, [0, 3, 5, 5], [1, 2, 4, 0, 3], [0, 1, 2], [2], dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_both_sides_single(npu_api, dtype):
    _run_batch(npu_api, [0, 3, 5, 5], [1, 2, 4, 0, 3], [0], [2], dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_duplicate_edges_and_queries(npu_api, dtype):
    _run_batch(
        npu_api,
        [0, 3, 4, 6, 6],
        [1, 2, 2, 0, 2, 3],
        [0, 0, 2, 2, 2],
        [2, 2, 2, 2, 9],
        dtype,
    )


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_unsorted_row_columns(npu_api, dtype):
    _run_batch(npu_api, [0, 3], [3, 1, 2], [0, 0, 0], [2, 4, 3], dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_query(npu_api, dtype):
    actual = _run_batch(npu_api, [0, 2], [1, 0], [], [], dtype)
    assert actual.numel() == 0


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_rows_and_empty_matrix(npu_api, dtype):
    _run_batch(npu_api, [0, 0, 0], [], [0, 1], [0, 1], dtype)
    _run_batch(npu_api, [0], [], [0, 1], [0, 1], dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_out_of_range_and_negative_queries(npu_api, dtype):
    _run_batch(npu_api, [0, 2, 3], [1, 2, 0], [0, 1, 2, -1, 4], [2, 0, 0, 0, 0], dtype)
    _run_batch(npu_api, [0, 2, 3], [1, 2, 0], [0, 0, 0], [-1, 5, 100], dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_long_row(npu_api, dtype):
    indices = list(range(2048))
    _run_batch(npu_api, [0, 2048], indices, [0, 0, 0], [0, 1024, 2047], dtype)
    _run_batch(npu_api, [0, 2048], indices, [0, 0, 0], [2048, -1, 7], dtype)


def test_large_int64_columns(npu_api):
    big = 1 << 40
    _run_batch(npu_api, [0, 2], [big, big + 1], [0, 0, 0], [0, big, big + 1], torch.int64)
    indptr = torch.tensor([0, 2], dtype=torch.int64, device="npu")
    indices = torch.tensor([big, big + 1], dtype=torch.int64, device="npu")
    assert npu_api.csr_is_nonzero_scalar(indptr, indices, 0, big + 1, big + 2) is True
    assert npu_api.csr_is_nonzero_scalar(indptr, indices, 0, 0, big + 2) is False


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
@pytest.mark.parametrize("count", [4096, 100000])
def test_many_queries(npu_api, dtype, count):
    num_rows = 64
    base = torch.arange(num_rows, dtype=dtype)
    indptr = (torch.arange(num_rows + 1, dtype=dtype) * 3)
    indices = torch.stack((base, base + 10, base + 20), dim=1).reshape(-1)
    rows = torch.arange(count, dtype=torch.int64) % num_rows
    cols = rows + 20
    rows = rows.to(dtype)
    cols = cols.to(dtype)
    expected = torch.ones(count, dtype=dtype)

    actual = npu_api.csr_is_nonzero(indptr.npu(), indices.npu(), rows.npu(), cols.npu())
    _assert_exact(actual, expected)

    cols[-1] = 99
    expected[-1] = 0
    actual = npu_api.csr_is_nonzero(indptr.npu(), indices.npu(), rows.npu(), cols.npu())
    _assert_exact(actual, expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_inputs_unchanged(npu_api, dtype):
    indptr = torch.tensor([0, 2, 3], dtype=dtype, device="npu")
    indices = torch.tensor([1, 2, 0], dtype=dtype, device="npu")
    rows = torch.tensor([0, 1], dtype=dtype, device="npu")
    cols = torch.tensor([2, 0], dtype=dtype, device="npu")
    expected = cpu_reference(indptr.cpu(), indices.cpu(), rows.cpu(), cols.cpu())
    before = [tensor.cpu().clone() for tensor in (indptr, indices, rows, cols)]

    actual = npu_api.csr_is_nonzero(indptr, indices, rows, cols)
    _assert_exact(actual, expected)
    for saved, tensor in zip(before, (indptr, indices, rows, cols)):
        assert torch.equal(saved, tensor.cpu())


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_noncontiguous_inputs(npu_api, dtype):
    indptr_cpu = torch.tensor([0, 2, 3], dtype=dtype)
    indices_cpu = torch.tensor([1, 2, 0], dtype=dtype)
    rows_cpu = torch.tensor([0, 0, 1], dtype=dtype)
    cols_cpu = torch.tensor([2, 1, 0], dtype=dtype)
    expected = cpu_reference(indptr_cpu, indices_cpu, rows_cpu, cols_cpu)

    indptr = _npu_noncontiguous([0, 2, 3], dtype)
    indices = _npu_noncontiguous([1, 2, 0], dtype)
    rows = _npu_noncontiguous([0, 0, 1], dtype)
    cols = _npu_noncontiguous([2, 1, 0], dtype)
    for tensor in (indptr, indices, rows, cols):
        assert not tensor.is_contiguous()

    actual = npu_api.csr_is_nonzero(indptr, indices, rows, cols)
    _assert_exact(actual, expected)
    assert npu_api.csr_is_nonzero_scalar(indptr, indices, 0, 2, 4) is True
    assert npu_api.csr_is_nonzero_scalar(indptr, indices, 1, 0, 4) is True


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_stream_consumer_ordering(npu_api, dtype):
    indptr_cpu = torch.tensor([0, 2, 3], dtype=dtype)
    indices_cpu = torch.tensor([1, 2, 0], dtype=dtype)
    rows_cpu = torch.tensor([0, 0, 1], dtype=dtype)
    cols_cpu = torch.tensor([2, 1, 0], dtype=dtype)
    expected = cpu_reference(indptr_cpu, indices_cpu, rows_cpu, cols_cpu)

    indptr, indices = _valid_npu_csr(dtype)
    rows, cols = _npu_queries(dtype)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        actual = npu_api.csr_is_nonzero(indptr, indices, rows, cols)
        touched = actual + 1
    stream.synchronize()
    _assert_exact(actual, expected)
    torch.testing.assert_close(touched.cpu(), expected + 1, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_output_metadata(npu_api, dtype):
    indptr, indices = _valid_npu_csr(dtype)
    rows, cols = _npu_queries(dtype)
    out = npu_api.csr_is_nonzero(indptr, indices, rows, cols)
    assert out.device.type == "npu"
    assert out.dtype == dtype
    assert out.shape == (3,)
    assert not out.requires_grad


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_batch_scalar_consistency(npu_api, dtype):
    # Row 1 is empty; rows 0 and 2 have duplicate and unsorted columns.
    indptr = torch.tensor([0, 3, 3, 5], dtype=dtype, device="npu")
    indices = torch.tensor([2, 0, 2, 4, 1], dtype=dtype, device="npu")
    rows = torch.arange(3, dtype=dtype, device="npu").repeat_interleave(5)
    cols = torch.arange(5, dtype=dtype, device="npu").repeat(3)
    expected = cpu_reference(indptr.cpu(), indices.cpu(), rows.cpu(), cols.cpu())
    batch = npu_api.csr_is_nonzero(indptr, indices, rows, cols)
    _assert_exact(batch, expected)
    # Only in-range queries are compared: the scalar overload rejects
    # out-of-range rows/cols while the batch overload reports a miss.
    for row, col, want in zip(rows.cpu().tolist(), cols.cpu().tolist(),
                              expected.tolist()):
        scalar = npu_api.csr_is_nonzero_scalar(indptr, indices, row, col, 5)
        assert isinstance(scalar, bool)
        assert scalar == bool(want)

    rows_one = torch.tensor([0], dtype=dtype, device="npu")
    cols_span = torch.arange(5, dtype=dtype, device="npu")
    expected = cpu_reference(indptr.cpu(), indices.cpu(), rows_one.cpu(), cols_span.cpu())
    batch = npu_api.csr_is_nonzero(indptr, indices, rows_one, cols_span)
    _assert_exact(batch, expected)
    for col, want in zip(cols_span.cpu().tolist(), expected.tolist()):
        assert npu_api.csr_is_nonzero_scalar(indptr, indices, 0, col, 5) == bool(want)

    rows_span = torch.arange(3, dtype=dtype, device="npu")
    cols_one = torch.tensor([2], dtype=dtype, device="npu")
    expected = cpu_reference(indptr.cpu(), indices.cpu(), rows_span.cpu(), cols_one.cpu())
    batch = npu_api.csr_is_nonzero(indptr, indices, rows_span, cols_one)
    _assert_exact(batch, expected)
    for row, want in zip(rows_span.cpu().tolist(), expected.tolist()):
        assert npu_api.csr_is_nonzero_scalar(indptr, indices, row, 2, 5) == bool(want)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_scalar_basics(npu_api, dtype):
    indptr, indices = _valid_npu_csr(dtype)
    cases = (
        (0, 1, True),
        (0, 2, True),
        (0, 0, False),
        (1, 0, True),
        (1, 1, False),
    )
    for row, col, expected in cases:
        actual = npu_api.csr_is_nonzero_scalar(indptr, indices, row, col, 4)
        assert isinstance(actual, bool)
        assert actual is expected
        assert actual == scalar_reference(indptr.cpu(), indices.cpu(), row, col, 4)

    empty_row_indptr = torch.tensor([0, 3, 5, 5], dtype=dtype, device="npu")
    empty_row_indices = torch.tensor([1, 2, 4, 0, 3], dtype=dtype, device="npu")
    assert npu_api.csr_is_nonzero_scalar(
        empty_row_indptr, empty_row_indices, 2, 0, 8
    ) is False


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_scalar_rejects_out_of_range(npu_api, dtype):
    indptr, indices = _valid_npu_csr(dtype)
    for row, col in ((-1, 1), (2, 1), (0, -1), (0, 4)):
        with pytest.raises(RuntimeError, match="csr_is_nonzero_scalar"):
            npu_api.csr_is_nonzero_scalar(indptr, indices, row, col, 4)


def test_scalar_rejects_negative_num_cols(npu_api):
    indptr, indices = _valid_npu_csr(torch.int64)
    with pytest.raises(RuntimeError, match="csr_is_nonzero_scalar"):
        npu_api.csr_is_nonzero_scalar(indptr, indices, 0, 0, -1)


def test_scalar_empty_matrix(npu_api):
    indptr = torch.tensor([0], dtype=torch.int64, device="npu")
    indices = torch.empty(0, dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero_scalar"):
        npu_api.csr_is_nonzero_scalar(indptr, indices, 0, 0, 1)


def test_scalar_rejects_int32_overflow(npu_api):
    indptr = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    indices = torch.tensor([0], dtype=torch.int32, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero_scalar"):
        npu_api.csr_is_nonzero_scalar(indptr, indices, 0, 1 << 31, 1 << 32)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_pybind_direct(npu_api, dtype):
    from ops_gnn import _pybind

    indptr, indices = _valid_npu_csr(dtype)
    rows, cols = _npu_queries(dtype)
    expected = cpu_reference(indptr.cpu(), indices.cpu(), rows.cpu(), cols.cpu())
    out = _pybind.csr_is_nonzero(indptr, indices, rows, cols)
    _assert_exact(out, expected)
    assert _pybind.csr_is_nonzero_scalar(indptr, indices, 0, 2, 4) is True
    assert _pybind.csr_is_nonzero_scalar(indptr, indices, 0, 3, 4) is False


def test_rejects_cpu_tensor(npu_api):
    indptr = torch.tensor([0, 2, 3], dtype=torch.int64)
    indices = torch.tensor([1, 2, 0], dtype=torch.int64)
    rows = torch.tensor([0, 0, 1], dtype=torch.int64)
    cols = torch.tensor([2, 1, 0], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows, cols)


def test_rejects_non_index_dtype(npu_api):
    indptr, indices = _valid_npu_csr(torch.int64)
    rows, cols = _npu_queries(torch.int64)
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(
            indptr.float(), indices.float(), rows.float(), cols.float()
        )


def test_rejects_non_1d_inputs(npu_api):
    indptr, indices = _valid_npu_csr(torch.int64)
    rows, cols = _npu_queries(torch.int64)
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows.unsqueeze(0), cols)
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows[:1].squeeze(0), cols)


def test_rejects_dtype_mismatch(npu_api):
    indptr, indices = _valid_npu_csr(torch.int64)
    rows = torch.tensor([0, 0, 1], dtype=torch.int32, device="npu")
    cols = torch.tensor([2, 1, 0], dtype=torch.int32, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows, cols)


def test_scalar_rejects_cpu_tensors(npu_api):
    indptr = torch.tensor([0, 2, 3], dtype=torch.int64)
    indices = torch.tensor([1, 2, 0], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="csr_is_nonzero_scalar"):
        npu_api.csr_is_nonzero_scalar(indptr, indices, 0, 1, 4)


def test_rejects_device_mismatch(npu_api):
    indptr, indices = _valid_npu_csr(torch.int64)
    rows, cols = _npu_queries(torch.int64)
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows.cpu(), cols)


def test_rejects_query_length_mismatch(npu_api):
    indptr, indices = _valid_npu_csr(torch.int64)
    rows = torch.tensor([0, 0], dtype=torch.int64, device="npu")
    cols = torch.tensor([1, 2, 0], dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows, cols)


@pytest.mark.parametrize("row_len,col_len", ((0, 1), (1, 0), (0, 3), (3, 0)))
def test_rejects_one_sided_empty_query(npu_api, row_len, col_len):
    indptr, indices = _valid_npu_csr(torch.int64)
    rows = torch.zeros(row_len, dtype=torch.int64, device="npu")
    cols = torch.zeros(col_len, dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows, cols)


@pytest.mark.parametrize(
    "indptr,indices,rows,cols",
    [
        ([1, 1], [0], [0], [0]),
        ([0, 2], [0], [0], [0]),
        ([0, 2, 1], [0], [0], [0]),
    ],
)
def test_rejects_malformed_indptr(npu_api, indptr, indices, rows, cols):
    indptr_t = torch.tensor(indptr, dtype=torch.int64, device="npu")
    indices_t = torch.tensor(indices, dtype=torch.int64, device="npu")
    rows_t = torch.tensor(rows, dtype=torch.int64, device="npu")
    cols_t = torch.tensor(cols, dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr_t, indices_t, rows_t, cols_t)


def test_rejects_malformed_indptr_for_empty_query(npu_api):
    indptr = torch.tensor([0, 2], dtype=torch.int64, device="npu")
    indices = torch.tensor([0], dtype=torch.int64, device="npu")
    empty = torch.empty(0, dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, empty, empty)


def test_rejects_empty_indptr(npu_api):
    indptr = torch.empty(0, dtype=torch.int64, device="npu")
    indices = torch.empty(0, dtype=torch.int64, device="npu")
    rows = torch.tensor([0], dtype=torch.int64, device="npu")
    cols = torch.tensor([0], dtype=torch.int64, device="npu")
    with pytest.raises(RuntimeError, match="csr_is_nonzero"):
        npu_api.csr_is_nonzero(indptr, indices, rows, cols)
