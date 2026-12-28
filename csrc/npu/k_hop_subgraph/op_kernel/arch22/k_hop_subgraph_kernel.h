/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

#include "kernel_operator.h"
#include "k_hop_subgraph/op_kernel/arch22/k_hop_subgraph_tiling.h"

namespace opsgnn {
namespace k_hop_subgraph {

using namespace AscendC;

constexpr uint8_t kMaskOn = 1;
constexpr uint8_t kMaskOff = 0;
constexpr int64_t kCountEntries = 2;
constexpr int64_t kCountSubset = 0;
constexpr int64_t kCountEdges = 1;

/**
 * Single-AIV k-hop subgraph extraction mirroring PyG k_hop_subgraph.
 *
 * Edges are stored as a flat [2, E] pair: row0 at [0, E) and row1 at [E, 2E).
 * For source_to_target flow the center/target is row1 and the neighbor/source
 * is row0; target_to_source swaps the roles. Hops accumulate a preserved edge
 * mask; when directed is false the returned mask is the induced edge mask over
 * the final subset instead. The subset is emitted in ascending node order and
 * mapping rewrites the original seed entries to subset positions.
 */
template <typename IdT>
class KernelKHopSubgraph {
public:
    __aicore__ inline KernelKHopSubgraph() {}

    __aicore__ inline void Init(
        GM_ADDR edgeIndex, GM_ADDR seed, GM_ADDR subsetMask, GM_ADDR frontierA,
        GM_ADDR frontierB, GM_ADDR preserved, GM_ADDR rank, GM_ADDR outSubset,
        GM_ADDR outMapping, GM_ADDR outEdge, GM_ADDR outEdgeMask, GM_ADDR outCounts,
        const KHopSubgraphTiling& tiling)
    {
        tiling_ = tiling;
        const uint64_t nodeCount = static_cast<uint64_t>(tiling.numNodes);
        const uint64_t edgeCount = static_cast<uint64_t>(tiling.numEdges);
        edgeIndexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(edgeIndex), edgeCount * 2);
        seedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(seed),
                                static_cast<uint64_t>(tiling.seedCount));
        subsetMaskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(subsetMask), nodeCount);
        frontierAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(frontierA), nodeCount);
        frontierBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(frontierB), nodeCount);
        preservedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(preserved), edgeCount);
        rankGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rank), nodeCount);
        outSubsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outSubset), nodeCount);
        outMappingGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outMapping),
                                      static_cast<uint64_t>(tiling.seedCount));
        outEdgeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outEdge), edgeCount * 2);
        outEdgeMaskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(outEdgeMask), edgeCount);
        countsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(outCounts), kCountEntries);
    }

    __aicore__ inline void Process()
    {
        InitializeFrontier();
        RunHops();
        const int64_t subsetSize = BuildSortedSubset();
        const int64_t keptEdges = BuildEdges();
        countsGm_.SetValue(kCountSubset, subsetSize);
        countsGm_.SetValue(kCountEdges, keptEdges);
    }

private:
    __aicore__ inline IdT Row0(int64_t edge) const
    {
        return edgeIndexGm_.GetValue(static_cast<uint64_t>(edge));
    }

    __aicore__ inline IdT Row1(int64_t edge) const
    {
        return edgeIndexGm_.GetValue(static_cast<uint64_t>(tiling_.numEdges) +
                                     static_cast<uint64_t>(edge));
    }

    __aicore__ inline IdT CenterVertex(int64_t edge) const
    {
        if (tiling_.flow == kFlowSourceToTarget) {
            return Row1(edge);
        }
        return Row0(edge);
    }

    __aicore__ inline IdT NeighborVertex(int64_t edge) const
    {
        if (tiling_.flow == kFlowSourceToTarget) {
            return Row0(edge);
        }
        return Row1(edge);
    }

    __aicore__ inline void InitializeFrontier()
    {
        for (int64_t i = 0; i < tiling_.seedCount; ++i) {
            const IdT node = seedGm_.GetValue(static_cast<uint64_t>(i));
            subsetMaskGm_.SetValue(node, kMaskOn);
            frontierAGm_.SetValue(node, kMaskOn);
        }
    }

    __aicore__ inline void ClearFrontier(GlobalTensor<uint8_t>& mask)
    {
        for (int64_t node = 0; node < tiling_.numNodes; ++node) {
            mask.SetValue(node, kMaskOff);
        }
    }

    __aicore__ inline int64_t ScanEdgesForHop(
        const GlobalTensor<uint8_t>& current, GlobalTensor<uint8_t>& next)
    {
        int64_t nextCount = 0;
        for (int64_t edge = 0; edge < tiling_.numEdges; ++edge) {
            const IdT center = CenterVertex(edge);
            if (current.GetValue(center) == kMaskOff) {
                continue;
            }
            preservedGm_.SetValue(edge, kMaskOn);
            const IdT neighbor = NeighborVertex(edge);
            if (next.GetValue(neighbor) != kMaskOff) {
                continue;
            }
            next.SetValue(neighbor, kMaskOn);
            subsetMaskGm_.SetValue(neighbor, kMaskOn);
            ++nextCount;
        }
        return nextCount;
    }

    __aicore__ inline bool RunEvenHop()
    {
        ClearFrontier(frontierBGm_);
        return ScanEdgesForHop(frontierAGm_, frontierBGm_) != 0;
    }

    __aicore__ inline bool RunOddHop()
    {
        ClearFrontier(frontierAGm_);
        return ScanEdgesForHop(frontierBGm_, frontierAGm_) != 0;
    }

    __aicore__ inline void RunHops()
    {
        for (int64_t hop = 0; hop < tiling_.numHops; ++hop) {
            const bool hasNext = ((hop & 1) == 0) ? RunEvenHop() : RunOddHop();
            if (!hasNext) {
                break;
            }
        }
    }

    __aicore__ inline int64_t BuildSortedSubset()
    {
        int64_t rank = 0;
        for (int64_t node = 0; node < tiling_.numNodes; ++node) {
            if (subsetMaskGm_.GetValue(node) == kMaskOff) {
                continue;
            }
            rankGm_.SetValue(node, static_cast<int32_t>(rank));
            outSubsetGm_.SetValue(static_cast<uint64_t>(rank), static_cast<IdT>(node));
            ++rank;
        }
        for (int64_t i = 0; i < tiling_.seedCount; ++i) {
            const IdT seedNode = seedGm_.GetValue(static_cast<uint64_t>(i));
            const int32_t seedRank = rankGm_.GetValue(static_cast<uint64_t>(seedNode));
            outMappingGm_.SetValue(static_cast<uint64_t>(i), static_cast<IdT>(seedRank));
        }
        return rank;
    }

    __aicore__ inline bool IsInducedEdge(int64_t edge) const
    {
        const IdT src = Row0(edge);
        const IdT dst = Row1(edge);
        return subsetMaskGm_.GetValue(src) != kMaskOff &&
               subsetMaskGm_.GetValue(dst) != kMaskOff;
    }

    __aicore__ inline bool ShouldKeepEdge(int64_t edge) const
    {
        if (tiling_.directed != 0) {
            return preservedGm_.GetValue(edge) != kMaskOff;
        }
        return IsInducedEdge(edge);
    }

    __aicore__ inline IdT RelabelVertex(IdT node) const
    {
        if (tiling_.relabel == 0) {
            return node;
        }
        return static_cast<IdT>(rankGm_.GetValue(static_cast<uint64_t>(node)));
    }

    __aicore__ inline int64_t BuildEdges()
    {
        int64_t kept = 0;
        for (int64_t edge = 0; edge < tiling_.numEdges; ++edge) {
            const bool keep = ShouldKeepEdge(edge);
            outEdgeMaskGm_.SetValue(edge, keep ? kMaskOn : kMaskOff);
            if (!keep) {
                continue;
            }
            const IdT src = RelabelVertex(Row0(edge));
            const IdT dst = RelabelVertex(Row1(edge));
            outEdgeGm_.SetValue(static_cast<uint64_t>(kept), src);
            outEdgeGm_.SetValue(static_cast<uint64_t>(tiling_.numEdges) +
                                static_cast<uint64_t>(kept), dst);
            ++kept;
        }
        return kept;
    }

    KHopSubgraphTiling tiling_{};
    GlobalTensor<IdT> edgeIndexGm_, seedGm_, outSubsetGm_, outMappingGm_, outEdgeGm_;
    GlobalTensor<uint8_t> subsetMaskGm_, frontierAGm_, frontierBGm_, preservedGm_, outEdgeMaskGm_;
    GlobalTensor<int32_t> rankGm_;
    GlobalTensor<int64_t> countsGm_;
};

}  // namespace k_hop_subgraph
}  // namespace opsgnn
