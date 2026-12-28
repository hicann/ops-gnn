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

namespace opsgnn {
namespace k_hop_subgraph {

constexpr uint32_t kFlowSourceToTarget = 0;
constexpr uint32_t kFlowTargetToSource = 1;

// Scalar launch parameters copied to the arch22 k-hop subgraph kernel.
struct KHopSubgraphTiling {
    int64_t numNodes;
    int64_t numEdges;
    int64_t seedCount;
    int64_t numHops;
    uint32_t flow;
    uint32_t directed;
    uint32_t relabel;
    uint32_t reserved;
};

}  // namespace k_hop_subgraph
}  // namespace opsgnn
