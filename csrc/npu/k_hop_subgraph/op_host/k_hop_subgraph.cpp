/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "k_hop_subgraph/op_host/k_hop_subgraph.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include <acl/acl.h>
#include <c10/core/DeviceType.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "k_hop_subgraph/op_kernel/arch22/k_hop_subgraph.h"

namespace opsgnn {
namespace {

const char* const kApi = "k_hop_subgraph";
constexpr int64_t kMaxExtent = std::numeric_limits<int32_t>::max();
constexpr int64_t kInferNumNodes = -1;

struct EdgeBounds {
    bool has_edges = false;
    int64_t min_node = 0;
    int64_t max_node = 0;
};

struct PreparedInputs {
    c10::DeviceIndex device_index = 0;
    torch::Tensor edge_index;
    torch::Tensor seed;
    int64_t num_nodes = 0;
    int64_t num_edges = 0;
    int64_t seed_count = 0;
    int64_t num_hops = 0;
    uint32_t flow = k_hop_subgraph::kFlowSourceToTarget;
    uint32_t directed = 0;
    uint32_t relabel = 0;
};

struct DeviceBuffers {
    torch::Tensor subset_mask;
    torch::Tensor frontier_a;
    torch::Tensor frontier_b;
    torch::Tensor preserved;
    torch::Tensor rank;
    torch::Tensor out_subset;
    torch::Tensor out_mapping;
    torch::Tensor out_edge;
    torch::Tensor out_edge_mask;
    torch::Tensor out_counts;
};

struct CountResult {
    int64_t subset_size = 0;
    int64_t kept_edges = 0;
};

torch::Tensor AsContiguous(const torch::Tensor& tensor)
{
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

void ValidateOptions(const KHopSubgraphOptions& options)
{
    TORCH_CHECK(options.num_hops >= 0 && options.num_hops <= kMaxExtent, kApi,
                ": num_hops must be in [0, ", kMaxExtent, "]");
    TORCH_CHECK(options.num_nodes == kInferNumNodes ||
                (options.num_nodes >= 0 && options.num_nodes <= kMaxExtent), kApi,
                ": num_nodes must be -1 (infer) or in [0, ", kMaxExtent, "]");
    TORCH_CHECK(options.flow == "source_to_target" || options.flow == "target_to_source",
                kApi, ": flow must be 'source_to_target' or 'target_to_source'");
}

uint32_t FlowCode(const std::string& flow)
{
    return flow == "source_to_target"
        ? k_hop_subgraph::kFlowSourceToTarget : k_hop_subgraph::kFlowTargetToSource;
}

void ValidateEdgeIndex(const torch::Tensor& edge_index)
{
    TORCH_CHECK(edge_index.defined(), kApi, ": edge_index must be defined");
    TORCH_CHECK(edge_index.device().type() == c10::DeviceType::PrivateUse1, kApi,
                ": edge_index must be an NPU tensor");
    TORCH_CHECK(edge_index.dim() == 2 && edge_index.size(0) == 2, kApi,
                ": edge_index must have shape [2, E]");
    TORCH_CHECK(edge_index.scalar_type() == at::kInt || edge_index.scalar_type() == at::kLong,
                kApi, ": edge_index dtype must be int32 or int64");
    TORCH_CHECK(edge_index.size(1) <= kMaxExtent, kApi, ": edge count exceeds int32 range");
}

void ValidateSeed(const torch::Tensor& seed, const torch::Tensor& edge_index)
{
    TORCH_CHECK(seed.defined(), kApi, ": node_idx must be defined");
    TORCH_CHECK(seed.device() == edge_index.device(), kApi,
                ": node_idx must be on the same NPU as edge_index");
    TORCH_CHECK(seed.dim() == 1, kApi, ": node_idx must be one-dimensional");
    TORCH_CHECK(seed.scalar_type() == edge_index.scalar_type(), kApi,
                ": node_idx dtype must match edge_index");
    TORCH_CHECK(seed.numel() <= kMaxExtent, kApi, ": node_idx count exceeds int32 range");
}

std::vector<int64_t> ReadSeedHost(const torch::Tensor& seed)
{
    if (seed.numel() == 0) {
        return {};
    }
    auto cpu = seed.to(at::kLong).cpu().contiguous();
    const auto* values = cpu.data_ptr<int64_t>();
    return std::vector<int64_t>(values, values + seed.numel());
}

EdgeBounds ReadEdgeBounds(const torch::Tensor& edge_index)
{
    EdgeBounds bounds;
    if (edge_index.size(1) == 0) {
        return bounds;
    }
    auto flat = torch::stack({edge_index.min(), edge_index.max()}).to(at::kLong).cpu();
    const auto* values = flat.data_ptr<int64_t>();
    bounds.has_edges = true;
    bounds.min_node = values[0];
    bounds.max_node = values[1];
    return bounds;
}

int64_t InferNumNodes(const KHopSubgraphOptions& options, const EdgeBounds& bounds,
                      const std::vector<int64_t>& seed_host)
{
    if (options.num_nodes != kInferNumNodes) {
        return options.num_nodes;
    }
    if (bounds.has_edges) {
        TORCH_CHECK(bounds.max_node >= 0 && bounds.max_node < kMaxExtent, kApi,
                    ": edge endpoint exceeds int32 node range");
        return bounds.max_node + 1;
    }
    if (!seed_host.empty()) {
        const int64_t max_seed = *std::max_element(seed_host.begin(), seed_host.end());
        TORCH_CHECK(max_seed >= 0 && max_seed < kMaxExtent, kApi,
                    ": node_idx entry exceeds int32 node range");
        return max_seed + 1;
    }
    return 0;
}

void ValidateRanges(const EdgeBounds& bounds, const std::vector<int64_t>& seed_host,
                    int64_t num_nodes)
{
    if (bounds.has_edges) {
        TORCH_CHECK(bounds.min_node >= 0, kApi, ": edge_index entries must be non-negative");
        TORCH_CHECK(bounds.max_node < num_nodes, kApi,
                    ": edge_index entries must be smaller than num_nodes");
    }
    for (int64_t value : seed_host) {
        TORCH_CHECK(value >= 0 && value < num_nodes, kApi,
                    ": node_idx entries must satisfy 0 <= node_idx[i] < num_nodes, got ", value);
    }
}

PreparedInputs PrepareInputs(const torch::Tensor& node_idx, const torch::Tensor& edge_index,
                             const KHopSubgraphOptions& options)
{
    ValidateOptions(options);
    ValidateEdgeIndex(edge_index);
    ValidateSeed(node_idx, edge_index);
    const torch::Tensor edge_contiguous = AsContiguous(edge_index);
    const torch::Tensor seed_contiguous = AsContiguous(node_idx);
    const std::vector<int64_t> seed_host = ReadSeedHost(seed_contiguous);
    const EdgeBounds bounds = ReadEdgeBounds(edge_contiguous);
    const int64_t num_nodes = InferNumNodes(options, bounds, seed_host);
    ValidateRanges(bounds, seed_host, num_nodes);

    PreparedInputs prepared;
    prepared.device_index = edge_index.device().index();
    prepared.edge_index = edge_contiguous;
    prepared.seed = seed_contiguous;
    prepared.num_nodes = num_nodes;
    prepared.num_edges = edge_contiguous.size(1);
    prepared.seed_count = seed_contiguous.numel();
    prepared.num_hops = options.num_hops;
    prepared.flow = FlowCode(options.flow);
    prepared.directed = options.directed ? 1u : 0u;
    prepared.relabel = options.relabel_nodes ? 1u : 0u;
    return prepared;
}

k_hop_subgraph::KHopSubgraphTiling BuildTiling(const PreparedInputs& prepared)
{
    k_hop_subgraph::KHopSubgraphTiling tiling{};
    tiling.numNodes = prepared.num_nodes;
    tiling.numEdges = prepared.num_edges;
    tiling.seedCount = prepared.seed_count;
    tiling.numHops = prepared.num_hops;
    tiling.flow = prepared.flow;
    tiling.directed = prepared.directed;
    tiling.relabel = prepared.relabel;
    tiling.reserved = 0;
    return tiling;
}

DeviceBuffers AllocateBuffers(const PreparedInputs& prepared)
{
    const auto edge_options = prepared.edge_index.options();
    const auto mask_options = edge_options.dtype(at::kByte);
    const int64_t num_nodes = prepared.num_nodes;
    const int64_t num_edges = prepared.num_edges;
    DeviceBuffers buffers;
    buffers.subset_mask = torch::zeros({num_nodes}, mask_options);
    buffers.frontier_a = torch::zeros({num_nodes}, mask_options);
    buffers.frontier_b = torch::zeros({num_nodes}, mask_options);
    buffers.preserved = torch::zeros({num_edges}, mask_options);
    buffers.rank = torch::zeros({num_nodes}, edge_options.dtype(at::kInt));
    buffers.out_subset = torch::empty({num_nodes}, edge_options);
    buffers.out_mapping = torch::empty({prepared.seed_count}, edge_options);
    buffers.out_edge = torch::empty({num_edges * 2}, edge_options);
    buffers.out_edge_mask = torch::empty({num_edges}, edge_options.dtype(at::kBool));
    buffers.out_counts = torch::empty({2}, edge_options.dtype(at::kLong));
    return buffers;
}

k_hop_subgraph::KHopSubgraphLaunchArgs BuildLaunchArgs(
    const PreparedInputs& prepared, const DeviceBuffers& buffers,
    const k_hop_subgraph::KHopSubgraphTiling& tiling)
{
    k_hop_subgraph::KHopSubgraphLaunchArgs args{};
    args.edgeIndex = prepared.edge_index.data_ptr();
    args.seed = prepared.seed.data_ptr();
    args.subsetMask = buffers.subset_mask.data_ptr();
    args.frontierA = buffers.frontier_a.data_ptr();
    args.frontierB = buffers.frontier_b.data_ptr();
    args.preserved = buffers.preserved.data_ptr();
    args.rank = buffers.rank.data_ptr();
    args.outSubset = buffers.out_subset.data_ptr();
    args.outMapping = buffers.out_mapping.data_ptr();
    args.outEdge = buffers.out_edge.data_ptr();
    args.outEdgeMask = buffers.out_edge_mask.data_ptr();
    args.outCounts = buffers.out_counts.data_ptr();
    args.tiling = &tiling;
    args.is64 = prepared.edge_index.scalar_type() == at::kLong;
    return args;
}

aclrtStream GetCurrentStream(c10::DeviceIndex device_index)
{
    aclrtStream stream = c10_npu::getCurrentNPUStream(device_index).stream(true);
    TORCH_CHECK(stream != nullptr, kApi, ": a valid current NPU stream is required");
    return stream;
}

CountResult ReadCounts(const DeviceBuffers& buffers)
{
    int64_t host[2] = {0, 0};
    TORCH_CHECK(aclrtMemcpy(host, sizeof(host), buffers.out_counts.data_ptr(), sizeof(host),
                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                kApi, ": count read-back failed");
    CountResult result;
    result.subset_size = host[0];
    result.kept_edges = host[1];
    TORCH_CHECK(result.subset_size >= 0 && result.subset_size <= buffers.out_subset.numel(),
                kApi, ": invalid sampled subset size");
    TORCH_CHECK(result.kept_edges >= 0 && result.kept_edges <= buffers.out_edge_mask.numel(),
                kApi, ": invalid sampled edge count");
    return result;
}

torch::Tensor BuildEdgeOutput(const DeviceBuffers& buffers, int64_t kept_edges,
                              int64_t num_edges)
{
    const auto edge_options = buffers.out_subset.options();
    if (kept_edges == 0) {
        return torch::empty({2, 0}, edge_options);
    }
    auto row0 = buffers.out_edge.narrow(0, 0, kept_edges);
    auto row1 = buffers.out_edge.narrow(0, num_edges, kept_edges);
    return torch::cat({row0, row1}).view({2, kept_edges});
}

KHopSubgraphResult BuildResult(const DeviceBuffers& buffers, const CountResult& counts,
                               const PreparedInputs& prepared)
{
    const auto edge_options = prepared.edge_index.options();
    torch::Tensor subset = counts.subset_size == 0
        ? torch::empty({0}, edge_options)
        : buffers.out_subset.narrow(0, 0, counts.subset_size).clone();
    torch::Tensor edge_index = BuildEdgeOutput(buffers, counts.kept_edges, prepared.num_edges);
    torch::Tensor mapping = buffers.out_mapping.contiguous();
    torch::Tensor edge_mask = buffers.out_edge_mask.contiguous();
    return std::make_tuple(subset, edge_index, mapping, edge_mask);
}

}  // namespace

KHopSubgraphResult KHopSubgraph(const torch::Tensor& node_idx,
                                const torch::Tensor& edge_index,
                                const KHopSubgraphOptions& options)
{
    const PreparedInputs prepared = PrepareInputs(node_idx, edge_index, options);
    const k_hop_subgraph::KHopSubgraphTiling tiling = BuildTiling(prepared);
    const DeviceBuffers buffers = AllocateBuffers(prepared);
    const k_hop_subgraph::KHopSubgraphLaunchArgs args =
        BuildLaunchArgs(prepared, buffers, tiling);
    c10_npu::OptionalNPUGuard device_guard(prepared.edge_index.device());
    aclrtStream stream = GetCurrentStream(prepared.device_index);
    k_hop_subgraph::LaunchKHopSubgraph(stream, args);
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, kApi,
                ": kernel synchronisation failed");
    const CountResult counts = ReadCounts(buffers);
    return BuildResult(buffers, counts, prepared);
}

}  // namespace opsgnn
