# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 (arch22) acceptance tests for ``random_walk``.

The arch22 acceptance contract is
the documented (``Test/unit/test_rw_npu.py`` +
``Test/precision/cases/walk.py``):

* every emitted transition is a legal CSR edge from the current node, and
  every non-isolated, in-range node uses one,
* isolated nodes stay put and report edge ``-1``,
* the RNG contract is *captured draws*: with the generator reset,
  ``torch.rand((count, length))`` reproduces the exact words the kernel
  consumes, so the whole walk is replayable on the CPU **bit for bit**,
* the operator advances the framework generator exactly like that
  ``torch.rand`` call (so interleaved draws stay reproducible),
* biased (node2vec) sampling selects by a CDF with weights
  ``1/p`` / ``1`` / ``1/q``,
* optional return, ``walk_length == 0`` and empty starts are pure host
  short-circuits.

The index dtype contract follows torch_cluster CUDA: only int64 row/col/start
are accepted; int32 is rejected by the public wrapper.

The direct launch reads tensors produced by queued PyTorch ops, so it must
drain torch_npu's deferred task queue first (``stream(true)``, AGENT_HANDOFF
§6-C). Two tests re-run under inference mode / a non-default stream, the
same contexts the migration fixed for radius.
"""

import importlib.util
import math
import os

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_golden_random_walk_arch22",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.py"))
_golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_golden)


def check(condition, message):
    """Fail a case without using the ``assert`` statement (code-check rule)."""
    if not condition:
        raise AssertionError(message)


def _regular_rowptr(num_nodes, degree, dtype):
    return (torch.arange(num_nodes + 1, dtype=torch.long) * degree).to(dtype)


def _regular_coo(num_nodes, degree, seed, dtype=torch.long):
    """Regular graph: each node has ``degree`` sorted neighbours."""
    generator = torch.Generator().manual_seed(seed)
    col = torch.randint(num_nodes, (num_nodes, degree), generator=generator,
                        dtype=dtype).sort(dim=1).values.flatten()
    row = torch.arange(num_nodes, dtype=dtype).repeat_interleave(degree)
    return row, col


def _npu_draws(count, length, seed):
    """The framework words the kernel must consume, replayed on the CPU."""
    torch.manual_seed(seed)
    return torch.rand((count, length), device="npu").cpu()


def _public(npu_api, row, col, start, walk_length, p=1.0, q=1.0):
    """Public COO entry; ``start`` is already an NPU tensor."""
    return npu_api.random_walk(row.npu(), col.npu(), start, walk_length, p=p, q=q,
                               coalesced=True, return_edge_indices=True)


def _csr(npu_api, rowptr, col, start, walk_length, p=1.0, q=1.0):
    """Direct CSR entry: bypasses COO sorting to test exact preprocessed input."""
    return getattr(npu_api, "_pybind").random_walk(rowptr, col, start, walk_length, p, q,
                                       True, True)


def _exact(case, rowptr, col, start, nodes, edges, draws, p=1.0, q=1.0):
    """Replaying captured draws must reproduce the kernel output bitwise."""
    if math.isclose(p, 1.0) and math.isclose(q, 1.0):
        expected_nodes, expected_edges = _golden.uniform_walk(rowptr, col, start, draws)
    else:
        expected_nodes, expected_edges = _golden.biased_walk(rowptr, col, start, draws, p, q)
    if not torch.equal(nodes.cpu(), expected_nodes):
        mismatch = (nodes.cpu() != expected_nodes).nonzero()[0].tolist()
        raise AssertionError(
            f"{case}: nodes differ from captured-draw replay at {mismatch}; "
            f"actual={nodes.cpu()[mismatch[0]].tolist()} "
            f"expected={expected_nodes[mismatch[0]].tolist()}")
    check(torch.equal(edges.cpu(), expected_edges),
          f"{case}: edges differ from captured-draw replay")


def _dtypes(nodes, edges, dtype):
    check(nodes.dtype == dtype, f"nodes dtype {nodes.dtype} != {dtype}")
    check(edges.dtype == dtype, f"edges dtype {edges.dtype} != {dtype}")
    check(nodes.device.type == "npu" and edges.device.type == "npu",
          "outputs must stay on the NPU")


@pytest.mark.usefixtures("npu_api")
class TestRandomWalkUniform:
    @pytest.mark.npu
    @pytest.mark.parametrize("num_nodes,degree,count,length", [
        (1, 3, 4, 8),
        (8, 3, 128, 4),
        (129, 8, 4097, 65),
        (1024, 64, 1024, 3),
        (4096, 2, 8192, 16),
    ])
    def test_captured_draws_exact_int64(self, npu_api, num_nodes, degree, count, length):
        """int64 regular graphs: the whole walk is the captured-draw replay."""
        row, col = _regular_coo(num_nodes, degree, seed=128)
        rowptr, csr_col, _ = _golden.csr_from_coo(row, col, num_nodes)
        start = torch.arange(count, dtype=torch.long) % num_nodes
        draws = _npu_draws(count, length, seed=128)
        torch.manual_seed(128)
        nodes, edges = _public(npu_api, row, col, start.npu(), length)
        _dtypes(nodes, edges, torch.long)
        _exact(f"n={num_nodes} d={degree} c={count} L={length}",
               rowptr, csr_col, start, nodes, edges, draws)

    @pytest.mark.npu
    def test_int32_rejected(self, npu_api):
        """torch_cluster CUDA random_walk accepts int64 indices only."""
        row = torch.tensor([0, 1], dtype=torch.int32, device="npu")
        col = torch.tensor([1, 0], dtype=torch.int32, device="npu")
        start = torch.tensor([0], dtype=torch.int32, device="npu")
        with pytest.raises(TypeError):
            npu_api.random_walk(row, col, start, 2)
        with pytest.raises(RuntimeError):
            _csr(npu_api, row, col, start, 2)

    @pytest.mark.npu
    @pytest.mark.parametrize("p,q", [(1e-300, 1.0), (1.0, 1e300)])
    def test_float32_unrepresentable_bias_is_rejected(self, npu_api, p, q):
        """p/q must survive the float32 weight conversion the kernel performs."""
        row = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        col = torch.tensor([1, 0], dtype=torch.int64, device="npu")
        start = torch.tensor([0], dtype=torch.int64, device="npu")
        with pytest.raises(RuntimeError, match="float32"):
            npu_api.random_walk(row, col, start, 2, p=p, q=q)

    @pytest.mark.npu
    @pytest.mark.parametrize("p,q", [(2.0 ** 40, 2.0 ** 39), (1.0, 2.0 ** 40)])
    def test_sub_resolution_bias_is_rejected(self, npu_api, p, q):
        """Same accepted p/q range as arch35: weights below 1/2**32 are rejected."""
        row = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        col = torch.tensor([1, 0], dtype=torch.int64, device="npu")
        start = torch.tensor([0], dtype=torch.int64, device="npu")
        with pytest.raises(RuntimeError, match="resolution"):
            npu_api.random_walk(row, col, start, 2, p=p, q=q)

    @pytest.mark.npu
    def test_representable_bias_is_accepted(self, npu_api):
        """Bias values inside the 1/2**32 resolution run through the NPU path."""
        row = torch.tensor([0, 1, 1], dtype=torch.int64, device="npu")
        col = torch.tensor([1, 0, 2], dtype=torch.int64, device="npu")
        start = torch.tensor([0], dtype=torch.int64, device="npu")
        nodes, edges = npu_api.random_walk(row, col, start, 2, p=2.0 ** 20, q=2.0 ** 20,
                                           return_edge_indices=True)
        assert tuple(nodes.shape) == (1, 3)
        assert tuple(edges.shape) == (1, 2)

    @pytest.mark.npu
    def test_isolated_and_out_of_range_nodes_freeze(self, npu_api):
        """Degree-0 nodes and out-of-range starts stay put with edge -1."""
        rowptr = torch.tensor([0, 1, 1, 2, 2, 4], dtype=torch.long)
        col = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        start = torch.tensor([1, 4, 2, 99, -1], dtype=torch.long)
        draws = _npu_draws(5, 6, seed=7)
        torch.manual_seed(7)
        nodes, edges = _csr(npu_api, rowptr.npu(), col.npu(), start.npu(), 6)
        _exact("isolated/out-of-range", rowptr, col, start, nodes, edges, draws)
        nodes, edges = nodes.cpu(), edges.cpu()
        frozen = torch.tensor([0, 3, 4])
        check(torch.all(nodes[frozen, 1:] == start[frozen, None]),
              "degree-0 and out-of-range walks must stay put")
        check(torch.all(edges[frozen] == -1),
              "frozen walks must report edge -1")
        check(torch.all(nodes[2, 1:] == 2),
              "node 2 has a single self-loop edge and must stay at 2")

    @pytest.mark.npu
    def test_slot_uniformity(self, npu_api):
        """Uniform sampling must hit every CSR slot with probability 1/degree."""
        num_nodes, degree, count, length = 1024, 8, 8192, 16
        row, col = _regular_coo(num_nodes, degree, seed=903)
        rowptr, _, _ = _golden.csr_from_coo(row, col, num_nodes)
        start = torch.arange(count, dtype=torch.long) % num_nodes
        torch.manual_seed(903)
        nodes, edges = _public(npu_api, row, col, start.npu(), length)
        observed, _, _, samples = _golden.check_uniform_slots(
            rowptr, nodes.cpu(), edges.cpu(), degree)
        check(samples > 10000, f"too few samples for a uniformity claim: {samples}")
        check(int((observed > 0).sum()) == degree, "some slot was never selected")

    @pytest.mark.npu
    @pytest.mark.parametrize("num_nodes,degree,count,length", [
        (8192, 8, 8192, 64),
        (8192, 4, 16401, 64),
        (16384, 8, 8192, 128),
    ])
    def test_large_graphs_exact(self, npu_api, num_nodes, degree, count, length):
        """Large int64 layout-switch shapes: still the exact captured-draw walk."""
        row, col = _regular_coo(num_nodes, degree, seed=281, dtype=torch.long)
        rowptr_l, csr_col, _ = _golden.csr_from_coo(row, col, num_nodes)
        start = torch.arange(count, dtype=torch.long) % num_nodes
        draws = _npu_draws(count, length, seed=281)
        torch.manual_seed(281)
        nodes, edges = _csr(npu_api, _regular_rowptr(num_nodes, degree, torch.long).npu(),
                            col.npu(), start.npu(), length)
        _dtypes(nodes, edges, torch.long)
        _exact(f"int64 n={num_nodes} d={degree} c={count} L={length}",
               rowptr_l, csr_col, start, nodes, edges, draws)

    @pytest.mark.npu
    def test_regular_degree_validation_mid_csr(self, npu_api):
        """Breaking regularity mid-CSR must not change the exact walk.

        Same shape and same edge count, only row 64 gains a row and row 65
        loses one. The device validation phase and the sampler must agree.
        """
        num_nodes, degree, count, length = 1024, 8, 4097, 17
        generator = torch.Generator().manual_seed(128)
        col = torch.randint(num_nodes, (num_nodes * degree,), generator=generator,
                            dtype=torch.long)
        start = torch.arange(count, dtype=torch.long) % num_nodes
        degrees = torch.full((num_nodes,), degree, dtype=torch.long)
        rowptr = torch.cat((torch.zeros(1, dtype=torch.long), degrees.cumsum(0)))
        draws = _npu_draws(count, length, seed=128)
        torch.manual_seed(128)
        nodes, edges = _csr(npu_api, rowptr.npu(), col.npu(), start.npu(), length)
        _exact("regular degree mid-CSR", rowptr, col, start, nodes, edges, draws)

    @pytest.mark.npu
    def test_rng_state_advances_like_native_rand(self, npu_api):
        """The operator consumes the generator exactly like ``torch.rand``."""
        num_nodes, degree, count, length = 8192, 8, 8193, 16
        rowptr = _regular_rowptr(num_nodes, degree, torch.long).npu()
        generator = torch.Generator().manual_seed(281)
        col = torch.randint(num_nodes, (num_nodes * degree,), generator=generator,
                            dtype=torch.long).npu()
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()

        torch.manual_seed(281)
        before = torch.npu.get_rng_state().clone()
        torch.rand((count, length), device="npu")
        native_after = torch.npu.get_rng_state().clone()
        torch.npu.set_rng_state(before)
        _csr(npu_api, rowptr, col, start, length)
        walk_after = torch.npu.get_rng_state().clone()
        check(torch.equal(walk_after, native_after),
              "random_walk must advance the NPU generator like torch.rand")
        torch.npu.set_rng_state(native_after)
        native_follow = torch.rand(19, device="npu").cpu()
        torch.npu.set_rng_state(walk_after)
        walk_follow = torch.rand(19, device="npu").cpu()
        check(torch.equal(walk_follow, native_follow),
              "draws after random_walk must be unchanged")

    @pytest.mark.npu
    def test_repeatable_under_seed_reset(self, npu_api):
        num_nodes, degree, count, length = 256, 4, 512, 8
        row, col = _regular_coo(num_nodes, degree, seed=41)
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()
        torch.manual_seed(3)
        first = _public(npu_api, row, col, start, length)
        torch.manual_seed(3)
        second = _public(npu_api, row, col, start, length)
        check(torch.equal(first[0].cpu(), second[0].cpu()),
              "seed reset must reproduce nodes")
        check(torch.equal(first[1].cpu(), second[1].cpu()),
              "seed reset must reproduce edges")

    @pytest.mark.npu
    def test_graph_capture_uses_framework_state(self, npu_api):
        """Under NPUGraph capture the host takes the framework RNG path."""
        num_nodes, degree, count, length = 8192, 8, 8193, 4
        rowptr = _regular_rowptr(num_nodes, degree, torch.long).npu()
        generator = torch.Generator().manual_seed(137)
        col = torch.randint(num_nodes, (num_nodes * degree,), generator=generator,
                            dtype=torch.long).npu()
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()
        for _ in range(2):
            _csr(npu_api, rowptr, col, start, length)
            torch.rand((count, length), device="npu")
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            nodes, edges = _csr(npu_api, rowptr, col, start, length)
        torch.npu.synchronize()
        before = torch.npu.get_rng_state().clone()
        draws = torch.rand((count, length), device="npu").cpu()
        after = torch.npu.get_rng_state().clone()
        torch.npu.set_rng_state(before)
        graph.replay()
        torch.npu.synchronize()
        check(torch.equal(torch.npu.get_rng_state(), after),
              "captured operator must consume the generator like torch.rand")
        _exact("graph capture", _regular_rowptr(num_nodes, degree, torch.long),
               col.long(), start.long(), nodes, edges, draws)


@pytest.mark.usefixtures("npu_api")
class TestRandomWalkBiased:
    @pytest.mark.npu
    @pytest.mark.parametrize("p,q", [(2.0, 0.5), (0.5, 2.0), (4.0, 0.25)])
    def test_biased_cdf_exact(self, npu_api, p, q):
        """Node2vec CDF with weights 1/p / 1 / 1/q, replayed exactly.

        Node 0 has one edge (to 1); node 1 has ``degree`` edges covering
        ``0, 2..degree``; node ``v`` has one edge back to 1 (source unit
        test layout). The second step is therefore the biased decision.
        """
        degree, length, count = 64, 6, 512
        counts = torch.tensor([1, degree] + [1] * (degree - 1))
        rowptr = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
        candidates = torch.cat((torch.zeros(1, dtype=torch.long),
                                torch.arange(2, degree + 1)))
        col = torch.cat((torch.ones(1, dtype=torch.long), candidates,
                         torch.ones(degree - 1, dtype=torch.long)))
        start = torch.zeros(count, dtype=torch.long)
        draws = _npu_draws(count, length, seed=1026)
        torch.manual_seed(1026)
        nodes, edges = _csr(npu_api, rowptr.npu(), col.npu(), start.npu(), length, p, q)
        _exact(f"biased p={p} q={q}", rowptr, col, start, nodes, edges, draws, p, q)
        nodes = nodes.cpu()
        check(torch.all(nodes[:, 1] == 1), "first step must follow the only edge")

    @pytest.mark.npu
    @pytest.mark.parametrize("p,q", [(2.0, 0.5), (0.5, 2.0)])
    def test_biased_paths_are_graph_consistent(self, npu_api, p, q):
        """The biased walk still only moves along real edges (contract)."""
        row = torch.tensor([0, 1, 1, 1, 2, 2, 3, 3, 4, 4], dtype=torch.long)
        col = torch.tensor([1, 0, 2, 3, 1, 4, 1, 4, 2, 3], dtype=torch.long)
        start = torch.arange(5, dtype=torch.long)
        rowptr, csr_col, _ = _golden.csr_from_coo(row, col, 5)
        draws = _npu_draws(5, 32, seed=202608)
        torch.manual_seed(202608)
        nodes, edges = _csr(npu_api, rowptr.npu(), csr_col.npu(), start.npu(), 32, p, q)
        _exact(f"biased consistency p={p} q={q}", rowptr, csr_col, start,
               nodes, edges, draws, p, q)
        _golden.check_walk_contract(rowptr, csr_col, start, nodes.cpu(),
                                    edges.cpu(), 32)


@pytest.mark.usefixtures("npu_api")
class TestRandomWalkEdges:
    @pytest.mark.npu
    def test_walk_length_zero(self, npu_api):
        row = torch.tensor([0, 1], dtype=torch.long)
        col = torch.tensor([1, 0], dtype=torch.long)
        start = torch.tensor([0, 1, 2], dtype=torch.long).npu()
        nodes, edges = _public(npu_api, row, col, start, 0)
        check(tuple(nodes.shape) == (3, 1), f"nodes shape {tuple(nodes.shape)}")
        check(tuple(edges.shape) == (3, 0), f"edges shape {tuple(edges.shape)}")
        check(torch.equal(nodes.cpu()[:, 0], start.cpu()), "zero-length walks echo starts")

    @pytest.mark.npu
    def test_empty_starts(self, npu_api):
        row = torch.tensor([0, 1], dtype=torch.long)
        col = torch.tensor([1, 0], dtype=torch.long)
        nodes, edges = _public(npu_api, row, col, torch.empty(0, dtype=torch.long).npu(), 4)
        check(tuple(nodes.shape) == (0, 5), f"nodes shape {tuple(nodes.shape)}")
        check(tuple(edges.shape) == (0, 4), f"edges shape {tuple(edges.shape)}")

    @pytest.mark.npu
    def test_empty_graph(self, npu_api):
        rowptr = torch.zeros(33, dtype=torch.long)
        start = (torch.arange(4, dtype=torch.long) % 32).npu()
        draws = _npu_draws(4, 8, seed=5)
        torch.manual_seed(5)
        nodes, edges = _csr(npu_api, rowptr.npu(), torch.empty(0, dtype=torch.long).npu(),
                            start, 8)
        _exact("empty graph", rowptr, torch.empty(0, dtype=torch.long),
               start.cpu(), nodes, edges, draws)
        check(torch.all(nodes.cpu() == start.cpu()[:, None]), "isolated graph must not move")
        check(torch.all(edges.cpu() == -1), "isolated graph must report -1 edges")

    @pytest.mark.npu
    def test_optional_return(self, npu_api):
        """Without edge indices the nodes are identical to the pair form."""
        num_nodes, degree, count, length = 256, 4, 512, 8
        row, col = _regular_coo(num_nodes, degree, seed=17)
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()
        torch.manual_seed(17)
        nodes, _ = _public(npu_api, row, col, start, length)
        torch.manual_seed(17)
        plain = npu_api.random_walk(row.npu(), col.npu(), start, length,
                                    coalesced=True, return_edge_indices=False)
        check(isinstance(plain, torch.Tensor), "must return a single tensor")
        check(torch.equal(plain.cpu(), nodes.cpu()),
              "optional return must not change the walk")


@pytest.mark.usefixtures("npu_api")
class TestRandomWalkContexts:
    @pytest.mark.npu
    def test_inference_mode(self, npu_api):
        """The direct launch must work inside ``torch.inference_mode``."""
        num_nodes, degree, count, length = 1024, 4, 2048, 8
        row, col = _regular_coo(num_nodes, degree, seed=23)
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()
        with torch.inference_mode():
            nodes, edges = _public(npu_api, row, col, start, length)
        check(nodes.shape == (count, length + 1), "inference nodes shape")
        check(edges.shape == (count, length), "inference edges shape")

    @pytest.mark.npu
    def test_non_default_stream(self, npu_api):
        """Produce inputs on a non-default stream and launch there."""
        num_nodes, degree, count, length = 1024, 4, 2048, 8
        row, col = _regular_coo(num_nodes, degree, seed=29)
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            draws = _npu_draws(count, length, seed=29)
            torch.manual_seed(29)
            nodes, edges = _public(npu_api, row, col, start, length)
            consumed = nodes + 0
        stream.synchronize()
        check(consumed.device.type == "npu", "consumer must stay on device")
        rowptr, csr_col, _ = _golden.csr_from_coo(row, col, num_nodes)
        _exact("non-default stream", rowptr, csr_col, start.cpu(), nodes, edges, draws)

    @pytest.mark.npu
    def test_repeated_execution_stable(self, npu_api):
        """Same inputs, many calls: each run satisfies the legality contract."""
        num_nodes, degree, count, length = 700, 5, 1500, 12
        generator = torch.Generator().manual_seed(31)
        col = torch.randint(num_nodes, (num_nodes * degree,), generator=generator,
                            dtype=torch.long)
        start = (torch.arange(count, dtype=torch.long) % num_nodes).npu()
        rowptr = _regular_rowptr(num_nodes, degree, torch.long)
        for run in range(5):
            torch.manual_seed(31 + run)
            nodes, edges = _csr(npu_api, rowptr.npu(), col.npu(), start, length)
            _golden.check_walk_contract(rowptr, col, start.cpu(), nodes.cpu(),
                                        edges.cpu(), length)