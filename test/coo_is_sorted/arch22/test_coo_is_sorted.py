# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 COOIsSorted functional tests.

Covers int32/int64, sorted / row-unsorted / col-unsorted combinations, empty and
single-edge inputs, non-contiguous views, multi-block boundaries and the current
stream contract.
"""

import os

import pytest
import torch


def _load_golden():
    """Import the ``golden.py`` next to this module under its own name."""
    import importlib.util

    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_coo_is_sorted_arch22", os.path.join(directory, "golden.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_golden = _load_golden()
cpu_reference = _golden.cpu_reference

INDEX_DTYPES = (torch.int32, torch.int64)
RANDOM_SEED = 42
SORTED_CASES = (
    ([0, 0, 0, 1, 1, 2], [1, 2, 3, 0, 2, 1]),
    ([0, 0, 1], [2, 1, 0]),
    ([1, 0, 2], [0, 1, 2]),
    ([0, 0, 1], [1, 1, 0]),
    ([0, 1, 2], [5, 0, 0]),
    ([0, 0, 1, 0], [2, 1, 2, 3]),
    ([0, 1], [3, 2]),
    ([2, 1, 0], [0, 1, 2]),
    ([0, 1, 1, 1], [0, 5, 4, 6]),
)


def _assert_pair(actual, expected):
    assert isinstance(actual, tuple) and len(actual) == 2
    assert all(isinstance(flag, bool) for flag in actual), f"expected bools, got {actual!r}"
    assert actual == tuple(expected), f"{actual} != {expected}"


def _check_pair(api, row_cpu, col_cpu):
    expected = cpu_reference(row_cpu, col_cpu)
    actual = api.coo_is_sorted(row_cpu.npu(), col_cpu.npu())
    _assert_pair(actual, expected)
    return actual


def _run(api, row, col, dtype=torch.int64):
    row_cpu = torch.tensor(row, dtype=dtype)
    col_cpu = torch.tensor(col, dtype=dtype)
    return _check_pair(api, row_cpu, col_cpu)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
@pytest.mark.parametrize("row,col", SORTED_CASES)
def test_sortedness_combinations(npu_api, dtype, row, col):
    _run(npu_api, row, col, dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_empty_and_single_edge(npu_api, dtype):
    _run(npu_api, [], [], dtype=dtype)
    _run(npu_api, [0], [1], dtype=dtype)
    _run(npu_api, [7], [3], dtype=dtype)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_negative_and_large_ids_only_compared(npu_api, dtype):
    # Ids are only compared for ordering; there is no range check.
    _run(npu_api, [-3, -3, 2], [5, -1, -9], dtype=dtype)
    _run(npu_api, [-5, -3], [0, 1], dtype=dtype)


def _multi_block_large(dtype):
    edges = 4000
    rows = torch.arange(edges, dtype=dtype) // 16
    cols = torch.arange(edges, dtype=dtype) % 16
    return rows, cols


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_multi_block_sorted(npu_api, dtype):
    rows, cols = _multi_block_large(dtype)
    expected = cpu_reference(rows, cols)
    assert expected == (True, True)
    _assert_pair(npu_api.coo_is_sorted(rows.npu(), cols.npu()), expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_multi_block_boundary_violations(npu_api, dtype):
    rows, cols = _multi_block_large(dtype)
    # Violation at the first pair of block 1 (pair index 999) and inside block 3.
    broken_cols = cols.clone()
    broken_cols[999], broken_cols[1000] = 5, 4
    expected = cpu_reference(rows, broken_cols)
    assert expected == (True, False)
    _assert_pair(npu_api.coo_is_sorted(rows.npu(), broken_cols.npu()), expected)
    # Row violation in the last block makes both flags false.
    broken_rows = rows.clone()
    broken_rows[-1] = 0
    expected = cpu_reference(broken_rows, cols)
    assert expected == (False, False)
    _assert_pair(npu_api.coo_is_sorted(broken_rows.npu(), cols.npu()), expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_multi_block_many_blocks(npu_api, dtype):
    # 39999 edges -> 39998 pairs -> 40 blocks, every block owns a private
    # 64-byte slot; repeat to catch a lost/corrupted block flag.
    edges = 39999
    rows = torch.arange(edges, dtype=dtype) // 32
    cols = torch.arange(edges, dtype=dtype) % 32
    expected = cpu_reference(rows, cols)
    assert expected == (True, True)
    for _ in range(5):
        _assert_pair(npu_api.coo_is_sorted(rows.npu(), cols.npu()), expected)
    broken = cols.clone()
    broken[-1] = 0  # last block: same row, col decreases
    expected = cpu_reference(rows, broken)
    assert expected == (True, False)
    _assert_pair(npu_api.coo_is_sorted(rows.npu(), broken.npu()), expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_multi_chunk_per_block(npu_api, dtype):
    # 200k edges keeps multiple 1023-pair UB chunks per AIV on every core count.
    edges = 200_000
    rows = torch.arange(edges, dtype=dtype) // 64
    cols = torch.arange(edges, dtype=dtype) % 64
    _assert_pair(_check_pair(npu_api, rows, cols), (True, True))
    broken_cols = cols.clone()
    broken_cols[1024], broken_cols[1025] = 63, 0
    _assert_pair(_check_pair(npu_api, rows, broken_cols), (True, False))
    broken_rows = rows.clone()
    broken_rows[-1] = 0
    _assert_pair(_check_pair(npu_api, broken_rows, cols), (False, False))


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_random_inputs_match_golden(npu_api, dtype):
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    for edges, num_rows in ((33, 4), (1025, 64), (4097, 128)):
        rows = torch.randint(0, num_rows, (edges,), generator=generator, dtype=torch.int64).to(dtype)
        cols = torch.randint(0, num_rows, (edges,), generator=generator, dtype=torch.int64).to(dtype)
        _check_pair(npu_api, rows, cols)
        order = torch.argsort(rows.to(torch.int64) * num_rows + cols.to(torch.int64))
        _assert_pair(_check_pair(npu_api, rows[order], cols[order]), (True, True))


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_noncontiguous_inputs(npu_api, dtype):
    row = torch.tensor([0, 0, 1], dtype=dtype)
    col = torch.tensor([2, 1, 0], dtype=dtype)
    row_view = torch.stack((row, row), dim=1).npu()[:, 0]
    col_view = torch.stack((col, col), dim=1).npu()[:, 0]
    assert not row_view.is_contiguous()
    expected = cpu_reference(row, col)
    _assert_pair(npu_api.coo_is_sorted(row_view, col_view), expected)


@pytest.mark.parametrize("dtype", INDEX_DTYPES)
def test_stream_context(npu_api, dtype):
    row = torch.tensor([0, 0, 0, 1], dtype=dtype)
    col = torch.tensor([1, 2, 3, 0], dtype=dtype)
    expected = cpu_reference(row, col)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        out = npu_api.coo_is_sorted(row.npu(), col.npu())
    stream.synchronize()
    _assert_pair(out, expected)


def test_pybind_direct(npu_api):
    from ops_gnn import _pybind

    row = torch.tensor([0, 0, 1], dtype=torch.int64, device="npu")
    col = torch.tensor([2, 1, 0], dtype=torch.int64, device="npu")
    assert _pybind.coo_is_sorted(row, col) == (True, False)


def _valid_inputs(dtype=torch.int64):
    return (
        torch.tensor([0, 0, 1], dtype=dtype, device="npu"),
        torch.tensor([1, 2, 0], dtype=dtype, device="npu"),
    )


def test_rejects_cpu_tensor(npu_api):
    row, col = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_sorted"):
        npu_api.coo_is_sorted(row.cpu(), col.cpu())


def test_rejects_non_index_dtype(npu_api):
    row, col = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_sorted"):
        npu_api.coo_is_sorted(row.float(), col.float())


def test_rejects_two_dimensional_input(npu_api):
    row, col = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_sorted"):
        npu_api.coo_is_sorted(row.unsqueeze(0), col)


def test_rejects_dtype_mismatch(npu_api):
    row, col = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_sorted"):
        npu_api.coo_is_sorted(row, col.to(torch.int32))


def test_rejects_length_mismatch(npu_api):
    row, col = _valid_inputs()
    with pytest.raises(RuntimeError, match="coo_is_sorted"):
        npu_api.coo_is_sorted(row, col[:-1])
