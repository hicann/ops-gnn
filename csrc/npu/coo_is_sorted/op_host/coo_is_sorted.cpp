/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <tuple>

#include <c10/core/DeviceType.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "coo_is_sorted/op_host/coo_is_sorted.h"
#include "coo_is_sorted/op_kernel/arch22/coo_is_sorted.h"

namespace opsgnn {

namespace {

const char* const kApi = "coo_is_sorted";

void CheckIndexTensor(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), kApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, kApi, ": ", name, " must be an NPU tensor");
    TORCH_CHECK(tensor.dim() == 1, kApi, ": ", name, " must be 1-D");
    TORCH_CHECK(tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong, kApi, ": ", name,
                " must be int32 or int64");
}

void CheckInputs(const torch::Tensor& row, const torch::Tensor& col)
{
    CheckIndexTensor(row, "row");
    CheckIndexTensor(col, "col");
    TORCH_CHECK(col.scalar_type() == row.scalar_type(), kApi, ": row and col must have the same dtype");
    TORCH_CHECK(row.device() == col.device(), kApi, ": row and col must be on the same NPU");
    TORCH_CHECK(row.numel() == col.numel(), kApi, ": row and col must have the same length, got ", row.numel(),
                " and ", col.numel());
}

// AND the packed per-block flags (bit 0 row_sorted, bit 1 col_sorted).
std::tuple<bool, bool> ReduceFlags(const torch::Tensor& flagsHost, uint32_t blocks)
{
    const int32_t* flags = flagsHost.data_ptr<int32_t>();
    bool rowSorted = true;
    bool colSorted = true;
    for (uint32_t b = 0; b < blocks; ++b) {
        const int32_t packed = flags[static_cast<int64_t>(b) * kCooIsSortedFlagStride];
        rowSorted = rowSorted && ((packed & kRowSortedBit) != 0);
        colSorted = colSorted && ((packed & kColSortedBit) != 0);
    }
    // A row violation makes the whole COO unsorted regardless of column order.
    return {rowSorted, colSorted && rowSorted};
}

}  // namespace

std::tuple<bool, bool> coo_is_sorted(const torch::Tensor& row, const torch::Tensor& col)
{
    CheckInputs(row, col);
    const int64_t nnz = row.numel();
    if (nnz <= 1) {
        return {true, true};
    }

    c10_npu::OptionalNPUGuard deviceGuard(row.device());
    const torch::Tensor rowContiguous = row.is_contiguous() ? row : row.contiguous();
    const torch::Tensor colContiguous = col.is_contiguous() ? col : col.contiguous();
    const uint32_t blocks = CooIsSortedBlockCount(nnz);
    auto flags = torch::empty({static_cast<int64_t>(blocks) * kCooIsSortedFlagStride},
                              torch::TensorOptions().dtype(at::kInt).device(row.device()));
    auto stream = c10_npu::getCurrentNPUStream(row.device().index());
    CooIsSorted(rowContiguous.data_ptr(), colContiguous.data_ptr(), flags.data_ptr(), nnz, blocks,
                row.scalar_type() == at::kLong, stream);
    const torch::Tensor flagsHost = flags.to(torch::kCPU);
    return ReduceFlags(flagsHost, blocks);
}

}  // namespace opsgnn
