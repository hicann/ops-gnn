/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "k_hop_subgraph/op_kernel/arch22/k_hop_subgraph_kernel.h"

#include "k_hop_subgraph/op_kernel/arch22/k_hop_subgraph.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/k_hop_subgraph.cpp must be compiled for dav-2201 (A2/A3)"
#endif

#define K_HOP_SUBGRAPH_KERNEL_ARGS                                                            \
    GM_ADDR edgeIndex, GM_ADDR seed, GM_ADDR subsetMask, GM_ADDR frontierA,                  \
        GM_ADDR frontierB, GM_ADDR preserved, GM_ADDR rank, GM_ADDR outSubset,               \
        GM_ADDR outMapping, GM_ADDR outEdge, GM_ADDR outEdgeMask, GM_ADDR outCounts,         \
        opsgnn::k_hop_subgraph::KHopSubgraphTiling tiling

#define K_HOP_SUBGRAPH_KERNEL_BODY(indexType)                                                 \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                           \
    AscendC::TPipe pipe;                                                                      \
    opsgnn::k_hop_subgraph::KernelKHopSubgraph<indexType> op;                                 \
    op.Init(edgeIndex, seed, subsetMask, frontierA, frontierB, preserved, rank,               \
            outSubset, outMapping, outEdge, outEdgeMask, outCounts, tiling);                  \
    op.Process()

extern "C" __global__ __aicore__ void k_hop_subgraph_int32_kernel(K_HOP_SUBGRAPH_KERNEL_ARGS)
{
    K_HOP_SUBGRAPH_KERNEL_BODY(int32_t);
}

extern "C" __global__ __aicore__ void k_hop_subgraph_int64_kernel(K_HOP_SUBGRAPH_KERNEL_ARGS)
{
    K_HOP_SUBGRAPH_KERNEL_BODY(int64_t);
}

namespace opsgnn {
namespace k_hop_subgraph {

namespace {

uint8_t* MutBytes(const void* pointer)
{
    return static_cast<uint8_t*>(const_cast<void*>(pointer));
}

}  // namespace

void LaunchKHopSubgraph(aclrtStream stream, const KHopSubgraphLaunchArgs& args)
{
    const KHopSubgraphTiling& tiling = *args.tiling;
#define LAUNCH_K_HOP_KERNEL(kernelName)                                                       \
    kernelName<<<1, nullptr, stream>>>(                                                       \
        MutBytes(args.edgeIndex), MutBytes(args.seed), static_cast<uint8_t*>(args.subsetMask),\
        static_cast<uint8_t*>(args.frontierA), static_cast<uint8_t*>(args.frontierB),         \
        static_cast<uint8_t*>(args.preserved), static_cast<uint8_t*>(args.rank),              \
        static_cast<uint8_t*>(args.outSubset), static_cast<uint8_t*>(args.outMapping),        \
        static_cast<uint8_t*>(args.outEdge), static_cast<uint8_t*>(args.outEdgeMask),         \
        static_cast<uint8_t*>(args.outCounts), tiling)
    if (args.is64) {
        LAUNCH_K_HOP_KERNEL(k_hop_subgraph_int64_kernel);
    } else {
        LAUNCH_K_HOP_KERNEL(k_hop_subgraph_int32_kernel);
    }
#undef LAUNCH_K_HOP_KERNEL
}

}  // namespace k_hop_subgraph
}  // namespace opsgnn
