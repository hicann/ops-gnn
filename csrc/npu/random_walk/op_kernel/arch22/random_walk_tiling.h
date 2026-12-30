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

#ifndef OPSGNN_RANDOM_WALK_TILING_H
#define OPSGNN_RANDOM_WALK_TILING_H

#include <cstdint>

// Mechanical translation of the source BEGIN_TILING_DATA_DEF block
// (op_host/random_walk_tiling.h) into a plain POD struct.
//
// Field names, types and order are copied one-to-one from the macro definition
// so the kernel's `data.*` accesses are unchanged. The macro-generated struct
// packs its three float/int32 scalar pairs the same way: nine uint32 fields,
// then two floats, then one uint32, all 4-byte aligned.
namespace opsgnn {

struct RandomWalkTilingData {
    uint32_t numNodes;
    uint32_t numEdges;
    uint32_t numWalks;
    uint32_t walkLength;
    uint32_t nodesPitch;
    uint32_t edgesPitch;
    uint32_t walksPerCore;
    uint32_t phase;
    uint32_t checkBlocks;
    float p;
    float q;
    uint32_t outputMode;
    // Set once on the host: skip every edge-id store when the caller does not
    // request the edge sequence (return_edge_indices=False).
    uint32_t writeEdges;
};

static_assert(sizeof(RandomWalkTilingData) == 52, "unexpected random_walk tiling layout");

}  // namespace opsgnn

#endif  // OPSGNN_RANDOM_WALK_TILING_H