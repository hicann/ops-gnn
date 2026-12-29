/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_is_nonzero/op_host/csr_is_nonzero.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include <acl/acl.h>

#include "c10/core/DeviceGuard.h"
#include "common/aiv_launch_utils.h"
#include "common/csr_lookup_host.h"
#include "csr_is_nonzero/op_kernel/arch35/csr_is_nonzero.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const kApi = "csr_is_nonzero";
const char* const kScalarApi = "csr_is_nonzero_scalar";

using csr_lookup::CheckCsrMetadata;
using csr_lookup::CheckIndexTensor;
using csr_lookup::CheckInputs;
using csr_lookup::ContiguousInputs;
using csr_lookup::MakeContiguous;
using csr_lookup::ResolveValue;

struct QueryShape {
    int64_t rowLen;
    int64_t colLen;
    int64_t numQueries;
};

void CheckInt32Limits(int64_t numRows, int64_t nnz, int64_t numQueries)
{
    constexpr int64_t kLimit = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(numRows <= kLimit, kApi, ": num_rows ", numRows, " exceeds INT32_MAX");
    TORCH_CHECK(nnz <= kLimit, kApi, ": nnz ", nnz, " exceeds INT32_MAX");
    TORCH_CHECK(numQueries <= kLimit, kApi, ": query count ", numQueries,
                " exceeds INT32_MAX");
}

QueryShape GetQueryShape(const torch::Tensor& rows, const torch::Tensor& cols)
{
    const int64_t rowLen = rows.numel();
    const int64_t colLen = cols.numel();
    TORCH_CHECK((rowLen == 0) == (colLen == 0), kApi,
                ": rows and cols must both be empty or both be non-empty, got ", rowLen,
                " and ", colLen);
    TORCH_CHECK(rowLen == colLen || rowLen == 1 || colLen == 1, kApi,
                ": rows and cols must have equal lengths or one side length one, got ", rowLen,
                " and ", colLen);
    return QueryShape{rowLen, colLen, std::max(rowLen, colLen)};
}

void CheckScalarDtypeRange(at::ScalarType dtype, int64_t row, int64_t col)
{
    if (dtype != at::kInt) {
        return;
    }
    constexpr int64_t kLimit = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(row <= kLimit && col <= kLimit, kScalarApi,
                ": row and col must fit the int32 index dtype");
}

void CheckScalarQuery(const torch::Tensor& indptr, const torch::Tensor& indices, int64_t row,
                      int64_t col, int64_t numCols)
{
    CheckIndexTensor(indptr, "indptr", kScalarApi);
    CheckIndexTensor(indices, "indices", kScalarApi);
    TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), kScalarApi,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(indptr.device() == indices.device(), kScalarApi,
                ": indptr and indices must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, kScalarApi, ": indptr must hold at least one boundary");
    TORCH_CHECK(numCols >= 0, kScalarApi, ": num_cols must be non-negative, got ", numCols);
    const int64_t numRows = indptr.numel() - 1;
    TORCH_CHECK(row >= 0 && row < numRows, kScalarApi, ": row ", row, " is outside [0, ",
                numRows, ")");
    TORCH_CHECK(col >= 0 && col < numCols, kScalarApi, ": col ", col, " is outside [0, ",
                numCols, ")");
    CheckScalarDtypeRange(indices.scalar_type(), row, col);
}

template <typename IdT>
void LaunchTyped(uint32_t blocks, aclrtStream stream, const ContiguousInputs& inputs,
                 torch::Tensor& out, uint32_t numRows, uint32_t nnz, uint32_t numQueries,
                 uint32_t rowStride, uint32_t colStride)
{
    LaunchCsrIsNonzero<IdT>(
        blocks, stream, inputs.bounds.data_ptr<IdT>(), inputs.columns.data_ptr<IdT>(),
        inputs.rowIds.data_ptr<IdT>(), inputs.colIds.data_ptr<IdT>(), out.data_ptr<IdT>(),
        numRows, nnz, numQueries, rowStride, colStride);
}

void LaunchByDtype(const torch::Tensor& indices, uint32_t blocks, aclrtStream stream,
                   const ContiguousInputs& inputs, torch::Tensor& out, uint32_t numRows,
                   uint32_t nnz, uint32_t numQueries, uint32_t rowStride, uint32_t colStride)
{
    if (indices.scalar_type() == at::kInt) {
        LaunchTyped<int32_t>(blocks, stream, inputs, out, numRows, nnz, numQueries, rowStride,
                             colStride);
    } else {
        LaunchTyped<int64_t>(blocks, stream, inputs, out, numRows, nnz, numQueries, rowStride,
                             colStride);
    }
}

}  // namespace

torch::Tensor CsrIsNonzero(const torch::Tensor& indptr, const torch::Tensor& indices,
                           const torch::Tensor& rows, const torch::Tensor& cols)
{
    CheckInputs(indptr, indices, rows, cols, kApi);
    const QueryShape shape = GetQueryShape(rows, cols);
    const int64_t numRows = indptr.numel() - 1;
    const int64_t nnz = indices.numel();
    CheckInt32Limits(numRows, nnz, shape.numQueries);

    c10::DeviceGuard guard(indices.device());
    CheckCsrMetadata(indptr, indices, kApi);

    auto out = torch::empty({shape.numQueries}, rows.options());
    if (shape.numQueries == 0) {
        return out;
    }

    const auto value = ResolveValue(std::nullopt, indices, kApi);
    const auto inputs = MakeContiguous(indptr, indices, rows, cols, value);
    const aclrtStream stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }
    const uint32_t rowStride = (shape.rowLen == 1 && shape.colLen != 1) ? 0U : 1U;
    const uint32_t colStride = (shape.colLen == 1 && shape.rowLen != 1) ? 0U : 1U;
    const uint32_t blocks = ops_gnn::sparse::ResolveAivCoreNum(
        static_cast<uint32_t>(shape.numQueries));
    LaunchByDtype(indices, blocks, stream, inputs, out, static_cast<uint32_t>(numRows),
                  static_cast<uint32_t>(nnz), static_cast<uint32_t>(shape.numQueries), rowStride,
                  colStride);
    // Copies are owned by this call, so keep them alive until the raw kernel
    // has consumed them. Contiguous inputs keep the launch asynchronous.
    if (inputs.copied) {
        c10_npu::npuSynchronizeDevice();
    }
    return out;
}

bool CsrIsNonzeroScalar(const torch::Tensor& indptr, const torch::Tensor& indices, int64_t row,
                        int64_t col, int64_t numCols)
{
    CheckScalarQuery(indptr, indices, row, col, numCols);
    c10::DeviceGuard guard(indices.device());
    auto rows = torch::full({1}, row, indices.options());
    auto cols = torch::full({1}, col, indices.options());
    // The query ids are consumed by a raw AscendC launch, so make sure the
    // PyTorch fill kernels have landed before that launch is submitted.
    c10_npu::npuSynchronizeDevice();
    torch::Tensor result = CsrIsNonzero(indptr, indices, rows, cols);
    const aclrtStream stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, kScalarApi,
                ": query synchronization failed");
    return result.item<int64_t>() != 0;
}

}  // namespace opsgnn
