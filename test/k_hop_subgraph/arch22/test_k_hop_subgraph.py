# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests for k_hop_subgraph on Ascend A2/A3 (arch22)."""

import importlib.util
import itertools
import os

import pytest
import torch


def _load_golden():
    directory = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "_golden_k_hop_subgraph_arch22", os.path.join(directory, "golden.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_golden = _load_golden()
reference = _golden.reference
check_invariants = _golden.check_invariants
make_random_edge_index = _golden.make_random_edge_index


@pytest.fixture
def op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    torch.npu.set_device(int(os.environ.get("NPU_DEVICE_ID", "0")))
    from ops_gnn import k_hop_subgraph
    return k_hop_subgraph


def run_and_check(op, node_idx, num_hops, edge_index, *, relabel_nodes=False,
                  num_nodes=None, flow="source_to_target", directed=False):
    result = op(node_idx, num_hops, edge_index.npu(), relabel_nodes=relabel_nodes,
                num_nodes=num_nodes, flow=flow, directed=directed)
    check_invariants(node_idx, num_hops, edge_index, result, relabel_nodes,
                     num_nodes, flow, directed)
    return result


def test_pyg_examples(op):
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [2, 2, 4, 4, 6, 6]])
    subset, out_edge, mapping, edge_mask = run_and_check(
        op, 6, 2, edge_index, relabel_nodes=True)
    assert subset.cpu().tolist() == [2, 3, 4, 5, 6]
    assert out_edge.cpu().tolist() == [[0, 1, 2, 3], [2, 2, 4, 4]]
    assert mapping.cpu().tolist() == [4]
    assert edge_mask.cpu().tolist() == [False, False, True, True, True, True]

    edge_index = torch.tensor([[1, 2, 4, 5], [0, 1, 5, 6]])
    subset, out_edge, mapping, edge_mask = run_and_check(
        op, [0, 6], 2, edge_index, relabel_nodes=True)
    assert subset.cpu().tolist() == [0, 1, 2, 4, 5, 6]
    assert out_edge.cpu().tolist() == [[1, 2, 3, 4], [0, 1, 4, 5]]
    assert mapping.cpu().tolist() == [0, 5]
    assert edge_mask.cpu().tolist() == [True, True, True, True]

    edge_index = torch.tensor([[0, 1, 2, 3, 4, 4, 5],
                               [2, 2, 4, 4, 2, 6, 6]])
    subset, out_edge, mapping, edge_mask = run_and_check(
        op, 6, 2, edge_index, relabel_nodes=False, directed=True)
    assert subset.cpu().tolist() == [2, 3, 4, 5, 6]
    assert out_edge.cpu().tolist() == [[2, 3, 4, 5], [4, 4, 6, 6]]
    assert mapping.cpu().tolist() == [4]
    assert edge_mask.cpu().tolist() == [False, False, True, True, False, True, True]


@pytest.mark.parametrize(
    "flow,directed,relabel_nodes,expected_subset,expected_edges,expected_mapping,expected_mask",
    [
        ("source_to_target", False, False, [0, 1, 2, 3, 4],
         [[0, 1, 2, 3, 1, 4], [1, 2, 3, 4, 3, 2]], [2],
         [True, True, True, True, True, True]),
        ("source_to_target", False, True, [0, 1, 2, 3, 4],
         [[0, 1, 2, 3, 1, 4], [1, 2, 3, 4, 3, 2]], [2],
         [True, True, True, True, True, True]),
        ("source_to_target", True, False, [0, 1, 2, 3, 4],
         [[0, 1, 3, 4], [1, 2, 4, 2]], [2],
         [True, True, False, True, False, True]),
        ("source_to_target", True, True, [0, 1, 2, 3, 4],
         [[0, 1, 3, 4], [1, 2, 4, 2]], [2],
         [True, True, False, True, False, True]),
        ("target_to_source", False, False, [2, 3, 4],
         [[2, 3, 4], [3, 4, 2]], [0],
         [False, False, True, True, False, True]),
        ("target_to_source", False, True, [2, 3, 4],
         [[0, 1, 2], [1, 2, 0]], [0],
         [False, False, True, True, False, True]),
        ("target_to_source", True, False, [2, 3, 4],
         [[2, 3], [3, 4]], [0],
         [False, False, True, True, False, False]),
        ("target_to_source", True, True, [2, 3, 4],
         [[0, 1], [1, 2]], [0],
         [False, False, True, True, False, False]),
    ])
def test_flow_directed_relabel_pyg_expected(
        op, flow, directed, relabel_nodes, expected_subset, expected_edges,
        expected_mapping, expected_mask):
    edge_index = torch.tensor([[0, 1, 2, 3, 1, 4],
                               [1, 2, 3, 4, 3, 2]])
    subset, out_edge, mapping, edge_mask = run_and_check(
        op, 2, 2, edge_index, relabel_nodes=relabel_nodes,
        flow=flow, directed=directed)
    assert subset.cpu().tolist() == expected_subset
    assert out_edge.cpu().tolist() == expected_edges
    assert mapping.cpu().tolist() == expected_mapping
    assert edge_mask.cpu().tolist() == expected_mask


@pytest.mark.parametrize(
    "flow,directed,relabel_nodes,expected_subset,expected_edges,expected_mapping,expected_mask",
    [
        ("source_to_target", True, False, [2, 3, 4, 5],
         [[3, 5, 4, 3], [2, 4, 2, 2]], [2, 0, 2],
         [True, False, False, True, True, True]),
        ("source_to_target", False, True, [2, 3, 4, 5],
         [[1, 3, 2, 1], [0, 2, 0, 0]], [2, 0, 2],
         [True, False, False, True, True, True]),
        ("target_to_source", True, False, [1, 2, 4],
         [[2, 4], [1, 2]], [2, 1, 2],
         [False, False, True, False, True, False]),
        ("target_to_source", False, True, [1, 2, 4],
         [[1, 2], [0, 1]], [2, 1, 2],
         [False, False, True, False, True, False]),
    ])
def test_edge_order_and_mapping_preserved(
        op, flow, directed, relabel_nodes, expected_subset, expected_edges,
        expected_mapping, expected_mask):
    edge_index = torch.tensor([[3, 0, 2, 5, 4, 3],
                               [2, 1, 1, 4, 2, 2]])
    subset, out_edge, mapping, edge_mask = run_and_check(
        op, [4, 2, 4], 1, edge_index, relabel_nodes=relabel_nodes,
        num_nodes=6, flow=flow, directed=directed)
    assert subset.cpu().tolist() == expected_subset
    assert out_edge.cpu().tolist() == expected_edges
    assert mapping.cpu().tolist() == expected_mapping
    assert edge_mask.cpu().tolist() == expected_mask


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("flow", ["source_to_target", "target_to_source"])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("relabel_nodes", [False, True])
@pytest.mark.parametrize("num_hops", [0, 1, 2, 3])
def test_cycle_parameters(op, dtype, flow, directed, relabel_nodes, num_hops):
    edges = []
    for node in range(7):
        edges.append((node, (node + 1) % 7))
        edges.append((node, (node - 1) % 7))
    edge_index = torch.tensor(edges, dtype=dtype).t().contiguous()
    run_and_check(op, [0, 3], num_hops, edge_index, relabel_nodes=relabel_nodes,
                  num_nodes=7, flow=flow, directed=directed)


def test_random_graph_parameters(op):
    combinations = itertools.product(
        (torch.int32, torch.int64),
        ("source_to_target", "target_to_source"),
        (False, True))
    for dtype, flow, directed in combinations:
        edge_index = make_random_edge_index(40, 120, seed=11, dtype=dtype)
        for seed in ([0], [1, 5, 9], 12):
            run_and_check(op, seed, 2, edge_index, relabel_nodes=True,
                          flow=flow, directed=directed)


def test_seed_input_forms_and_duplicates(op):
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5], [2, 2, 4, 4, 6, 6]])
    for node_idx in (6, [6], (6,), torch.tensor([6]), torch.tensor([6], dtype=torch.int32)):
        run_and_check(op, node_idx, 2, edge_index, relabel_nodes=True)
    subset, _, mapping, _ = run_and_check(
        op, [6, 6, 2], 1, edge_index, relabel_nodes=False)
    assert subset.cpu().tolist() == [0, 1, 2, 4, 5, 6]
    assert mapping.cpu().tolist() == [5, 5, 2]
    cpu_seed = torch.tensor([6], dtype=torch.int64)
    run_and_check(op, cpu_seed, 2, edge_index, relabel_nodes=True)


def test_empty_and_degenerate_graphs(op):
    empty_edges = torch.empty((2, 0), dtype=torch.int64)
    subset, out_edge, mapping, edge_mask = run_and_check(
        op, [2, 0], 2, empty_edges, num_nodes=4)
    assert subset.cpu().tolist() == [0, 2]
    assert out_edge.shape == (2, 0)
    assert mapping.cpu().tolist() == [1, 0]
    assert edge_mask.shape == (0,)

    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    subset, out_edge, mapping, edge_mask = run_and_check(
        op, [], 2, edge_index, num_nodes=3)
    assert subset.numel() == 0
    assert out_edge.shape == (2, 0)
    assert mapping.numel() == 0
    assert edge_mask.cpu().tolist() == [False, False, False]

    directed_true = run_and_check(op, 0, 0, edge_index, directed=True)
    assert directed_true[1].numel() == 0
    directed_false = run_and_check(op, [0, 1], 0, edge_index, directed=False)
    assert directed_false[1].cpu().tolist() == [[0], [1]]


def test_parallel_edges_and_non_contiguous_inputs(op):
    edge_index = torch.tensor([[0, 0, 1, 2, 3, 4], [1, 1, 2, 3, 4, 5]])
    result = run_and_check(op, 2, 2, edge_index, relabel_nodes=True)
    assert result[1].cpu().tolist() == [[0, 0, 1], [1, 1, 2]]
    assert result[3].cpu().tolist() == [True, True, True, False, False, False]

    backing = torch.empty((2, 6), dtype=torch.int64)
    backing.copy_(edge_index)
    strided_base = torch.stack((edge_index.t().reshape(-1), edge_index.t().reshape(-1)), dim=1)
    non_contig = strided_base[:, 0].reshape(6, 2).t()
    assert not non_contig.is_contiguous()
    run_and_check(op, torch.tensor([1]), 2, non_contig, relabel_nodes=True)


def _expect_validation_error(op, *args, **kwargs):
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        op(*args, **kwargs)


def test_validation_rejections_options(op):
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    good = edge_index.npu()
    _expect_validation_error(op, 0, -1, good)
    _expect_validation_error(op, 0, True, good)
    _expect_validation_error(op, 0, 1, good, flow="bad")
    _expect_validation_error(op, 0, 1, good, num_nodes=-1)
    _expect_validation_error(op, 0, 1, good, num_nodes=True)
    _expect_validation_error(op, 0, 1, good, relabel_nodes=1)
    _expect_validation_error(op, 0, 1, good, directed=1)


def test_validation_rejections_edge_index(op):
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    good = edge_index.npu()
    _expect_validation_error(op, 0, 1, edge_index)
    _expect_validation_error(op, 0, 1, torch.tensor([[0, 1], [1, 2], [2, 3]]).npu())
    _expect_validation_error(op, 0, 1, torch.tensor([0, 1]).npu())
    _expect_validation_error(
        op, 0, 1, torch.tensor([[0, 1], [1, 2]], dtype=torch.float32).npu())
    bad_edges = torch.tensor([[0, 3], [1, 2]]).npu()
    _expect_validation_error(op, 0, 1, bad_edges, num_nodes=3)
    _expect_validation_error(
        op, 0, 1, torch.tensor([[-1, 0], [1, 2]]).npu())


def test_validation_rejections_seed(op):
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    good = edge_index.npu()
    _expect_validation_error(op, 3, 1, good)
    _expect_validation_error(op, [0, 99], 1, good)
    _expect_validation_error(op, -1, 1, good)
    _expect_validation_error(op, torch.tensor([[0]]).npu(), 1, good)
    _expect_validation_error(op, torch.tensor([0.0]).npu(), 1, good)
    _expect_validation_error(op, True, 1, good)
    _expect_validation_error(op, [0, True], 1, good)


def test_non_default_stream(op):
    edge_index = make_random_edge_index(64, 256, seed=5).npu()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        result = op([0, 1, 2], 2, edge_index, relabel_nodes=True)
        consumed = result[0] + 0
    stream.synchronize()
    assert consumed.device.type == "npu"
    check_invariants([0, 1, 2], 2, edge_index.cpu(), result, relabel_nodes=True)
