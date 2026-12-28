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

#include <acl/acl.h>
#include <cstdint>

#include "k_hop_subgraph/op_kernel/arch22/k_hop_subgraph_tiling.h"

namespace opsgnn {
namespace k_hop_subgraph {

struct KHopSubgraphLaunchArgs {
    const void* edgeIndex;
    const void* seed;
    void* subsetMask;
    void* frontierA;
    void* frontierB;
    void* preserved;
    void* rank;
    void* outSubset;
    void* outMapping;
    void* outEdge;
    void* outEdgeMask;
    void* outCounts;
    const KHopSubgraphTiling* tiling;
    bool is64;
};

// Launch the single-AIV k-hop subgraph kernel on the current stream.
void LaunchKHopSubgraph(aclrtStream stream, const KHopSubgraphLaunchArgs& args);

}  // namespace k_hop_subgraph
}  // namespace opsgnn
