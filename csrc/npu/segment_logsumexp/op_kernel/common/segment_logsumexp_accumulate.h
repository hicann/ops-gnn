/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_SEGMENT_LOGSUMEXP_ACCUMULATE_H
#define OPS_GNN_SEGMENT_LOGSUMEXP_ACCUMULATE_H

#include <cstdint>

#include "kernel_operator.h"
#include "segment_logsumexp/op_kernel/common/segment_logsumexp_tiling.h"

namespace SegmentLogSumExpNpu {

using namespace AscendC;

template <typename T>
struct TaskTensors;

// Neumaier summation for nonnegative exponential sums. The completed
// group and the widened input row are free to hold the smaller and larger
// addends. The same merge is used for the per-core workspace sums.
template <typename T>
__aicore__ inline void MergeBlock(TaskTensors<T>& tensors, int32_t valid)
{
    Min(tensors.groupSum, tensors.total, tensors.blockSum, valid);
    Max(tensors.wideRow, tensors.total, tensors.blockSum, valid);
    Add(tensors.total, tensors.total, tensors.blockSum, valid);
    Sub(tensors.wideRow, tensors.wideRow, tensors.total, valid);
    Add(tensors.groupSum, tensors.groupSum, tensors.wideRow, valid);
    Add(tensors.correction, tensors.correction, tensors.groupSum, valid);
}

// On arch22 CompareScalar and Select need complete 256-byte repeats.
// Pad only local scratch space, never the global row or workspace stride.
__aicore__ inline uint32_t CorrectionWidth(uint32_t width)
{
    constexpr uint32_t lanes = 256 / sizeof(float);
    return (width + lanes - 1) / lanes * lanes;
}

// Subtracting infinities can invalidate the correction. Keep the original
// sum on nonfinite lanes, including +inf from a clamped infinite shift.
template <typename T>
__aicore__ inline void ApplyCorrection(TaskTensors<T>& tensors, int32_t valid)
{
    // Keep the compare mask, both input tensors and the select destination
    // disjoint. Do not add a NaN correction on infinite lanes.
    const int32_t padded = static_cast<int32_t>(CorrectionWidth(valid));
    auto finite = tensors.groupSum.template ReinterpretCast<uint8_t>();
    CompareScalar(finite, tensors.total, SEGMENT_LOGSUMEXP_LARGEST_FLOAT, CMPMODE::LE, padded);
    Duplicate(tensors.blockSum, 0.0F, padded);
    Select(tensors.wideRow, finite, tensors.correction, tensors.blockSum,
           SELMODE::VSEL_TENSOR_TENSOR_MODE, padded);
    Add(tensors.total, tensors.total, tensors.wideRow, valid);
}

constexpr uint64_t SEGMENT_LOGSUMEXP_GROUP_ROWS = 32;

// Bound both inner addition chains to 32 terms independently of DMA batches.
template <typename T>
__aicore__ inline void AccumulateExp(TaskTensors<T>& tensors, uint64_t row, uint64_t rows,
                                     int32_t valid)
{
    constexpr uint64_t blockRows = SEGMENT_LOGSUMEXP_GROUP_ROWS * SEGMENT_LOGSUMEXP_GROUP_ROWS;
    if (rows <= SEGMENT_LOGSUMEXP_GROUP_ROWS) {
        Add(tensors.total, tensors.total, tensors.wideRow, valid);
        return;
    }
    if (row % SEGMENT_LOGSUMEXP_GROUP_ROWS == 0) {
        Duplicate(tensors.groupSum, 0.0F, valid);
    }
    Add(tensors.groupSum, tensors.groupSum, tensors.wideRow, valid);
    if ((row + 1) % SEGMENT_LOGSUMEXP_GROUP_ROWS != 0 && row + 1 != rows) {
        return;
    }
    if (row % blockRows < SEGMENT_LOGSUMEXP_GROUP_ROWS) {
        Duplicate(tensors.blockSum, 0.0F, valid);
    }
    Add(tensors.blockSum, tensors.blockSum, tensors.groupSum, valid);
    if ((row + 1) % blockRows == 0 || row + 1 == rows) {
        MergeBlock(tensors, valid);
    }
}

}  // namespace SegmentLogSumExpNpu

#endif  // OPS_GNN_SEGMENT_LOGSUMEXP_ACCUMULATE_H
