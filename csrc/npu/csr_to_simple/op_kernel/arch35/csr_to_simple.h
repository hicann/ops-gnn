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

namespace opsgnn {

// SIMT threads per AIV. Every thread owns a contiguous stripe of rows, so the
// lane count of a launch is `blocks * CSR_TO_SIMPLE_SIMT_THREADS` and the
// per-lane sums can be scanned by one thread.
constexpr uint32_t CSR_TO_SIMPLE_SIMT_THREADS = 256;

// Stage 1: count distinct columns of every row and write each row's offset
// inside its lane. `outIndptr[row]` holds that local offset, and
// `laneSums[lane]` holds the total number of output edges of the lane.
template <typename IdxT>
void LaunchCsrToSimpleCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                            const IdxT* indices, IdxT* outIndptr, IdxT* laneSums,
                            uint32_t numRows, uint32_t lanes);

// Stage 2: exclusive scan of the per-lane sums, in place. The closing boundary
// `outIndptr[numRows]` receives the total number of distinct edges, which the
// host reads back to size the output.
template <typename IdxT>
void LaunchCsrToSimpleScan(aclrtStream stream, IdxT* laneSums, IdxT* outIndptr,
                           uint32_t numRows, uint32_t lanes);

// Stage 3: emit sorted distinct columns, per-new-edge counts and the mapping
// from original edge id to new edge id. `outIndptr` still carries the local
// offsets from stage 1; each lane adds its base so the returned pointer is
// final. `edgeIds` is the original edge id aligned with the stored positions
// when `hasEdgeIds` is non-zero; when it is zero the original edge id is the
// position itself.
template <typename IdxT>
void LaunchCsrToSimpleFill(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                           const IdxT* indices, const IdxT* edgeIds, IdxT* laneSums,
                           IdxT* outIndptr, IdxT* outIndices, IdxT* outCount,
                           IdxT* edgeMap, uint32_t numRows, uint32_t lanes, uint32_t nnz,
                           uint32_t hasEdgeIds);

}  // namespace opsgnn
