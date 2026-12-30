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

#include "random_walk.h"

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"

#include "random_walk_kernel.h"
#include "random_walk_tiling.h"

namespace opsgnn {

template <typename IndexT>
__aicore__ inline void RunRandomWalk(GM_ADDR rowptr, GM_ADDR col, GM_ADDR start,
                                     GM_ADDR random, GM_ADDR walks, GM_ADDR edgeIds,
                                     GM_ADDR flags, RandomWalkTilingData tiling)
{
    KernelRandomWalk<IndexT> op;
    op.Init(rowptr, col, start, random, walks, edgeIds, flags,
            tiling.numNodes, tiling.numEdges, tiling.numWalks, tiling.walkLength,
            tiling.nodesPitch, tiling.edgesPitch, tiling.walksPerCore,
            tiling.phase, tiling.checkBlocks, tiling.p, tiling.q, tiling.outputMode,
            tiling.writeEdges, nullptr);
    op.Process();
}

__global__ __aicore__ void RandomWalkEntryInt32(GM_ADDR rowptr, GM_ADDR col, GM_ADDR start,
                                                GM_ADDR random, GM_ADDR walks, GM_ADDR edgeIds,
                                                GM_ADDR flags, RandomWalkTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunRandomWalk<int32_t>(rowptr, col, start, random, walks, edgeIds, flags, tiling);
}

__global__ __aicore__ void RandomWalkEntryInt64(GM_ADDR rowptr, GM_ADDR col, GM_ADDR start,
                                                GM_ADDR random, GM_ADDR walks, GM_ADDR edgeIds,
                                                GM_ADDR flags, RandomWalkTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunRandomWalk<int64_t>(rowptr, col, start, random, walks, edgeIds, flags, tiling);
}

// Single launch point for the migrated kernel.
//
// The source operator built one binary per CSR dtype (rw_npu.json declares the
// int64 and int32 binaries) and let TILING_KEY_IS pick the instantiation. Here
// the dtype decision is made once on the host: `wideIndex` selects one of two
// explicitly named, non-template entry symbols. A templated `__global__`
// instantiated over a non-float type is mis-mangled by the -xasc compiler
// (GM_ADDR arguments pick up the narrowed type), which surfaces as an undefined
// symbol at link time -- the same lesson that shaped radius.cpp.
//
// `blocks` is the source TilingFunc's context->SetBlockDim(blocks), recomputed
// on the host from the same tiling fields, so kernel GetBlockIdx()/GetBlockNum()
// see the identical range.
void LaunchRandomWalk(const void* rowptr, const void* col, const void* start, void* random,
                      void* walks, void* edge_ids, void* flags, bool wide_index,
                      const RandomWalkTilingData& tiling, uint32_t blocks, aclrtStream stream)
{
    if (wide_index) {
        RandomWalkEntryInt64<<<blocks, nullptr, stream>>>(
            (GM_ADDR)(rowptr), (GM_ADDR)(col), (GM_ADDR)(start), (GM_ADDR)(random),
            (GM_ADDR)(walks), (GM_ADDR)(edge_ids), (GM_ADDR)(flags), tiling);
    } else {
        RandomWalkEntryInt32<<<blocks, nullptr, stream>>>(
            (GM_ADDR)(rowptr), (GM_ADDR)(col), (GM_ADDR)(start), (GM_ADDR)(random),
            (GM_ADDR)(walks), (GM_ADDR)(edge_ids), (GM_ADDR)(flags), tiling);
    }
}

}  // namespace opsgnn
