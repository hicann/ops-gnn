/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_is_sorted/op_host/csr_is_sorted.h"

#include "csr_is_sorted/op_kernel/arch35/csr_is_sorted.h"

#include <cstdint>
#include <limits>

#include "c10/core/DeviceGuard.h"
#include "common/csr_lookup_host.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_is_sorted";

void CheckInputs(const torch::Tensor& indptr, const torch::Tensor& indices)
{
    using csr_lookup::CheckIndexTensor;
    CheckIndexTensor(indptr, "indptr", API_NAME);
    CheckIndexTensor(indices, "indices", API_NAME);
    TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), API_NAME,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(indptr.device() == indices.device(), API_NAME,
                ": indptr and indices must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, API_NAME, ": indptr must hold at least one boundary");
}

void CheckLimits(int64_t numRows, int64_t nnz)
{
    constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(numRows <= kMaxIndex, API_NAME, ": num_rows must be <= INT32_MAX, got ", numRows);
    TORCH_CHECK(nnz <= kMaxIndex, API_NAME, ": nnz must be <= INT32_MAX, got ", nnz);
}

torch::Tensor ContiguousOrCopy(const torch::Tensor& tensor, bool& copied)
{
    if (tensor.is_contiguous()) {
        return tensor;
    }
    copied = true;
    return tensor.contiguous();
}

template <typename IdT>
void LaunchTyped(aclrtStream stream, const torch::Tensor& bounds, const torch::Tensor& columns,
                 torch::Tensor& failure, int64_t numRows, int64_t nnz)
{
    LaunchCsrIsSorted<IdT>(stream, bounds.data_ptr<IdT>(), columns.data_ptr<IdT>(),
                           failure.data_ptr<int32_t>(), numRows, nnz);
}

}  // namespace

bool CsrIsSorted(const torch::Tensor& indptr, const torch::Tensor& indices)
{
    CheckInputs(indptr, indices);
    c10::DeviceGuard guard(indices.device());
    // Strict CSR metadata validation is part of this operator's contract: the
    // result is only defined for a well-formed indptr, and the kernel relies on
    // the boundaries being valid.
    csr_lookup::CheckCsrMetadata(indptr, indices, API_NAME);

    const int64_t numRows = indptr.numel() - 1;
    const int64_t nnz = indices.numel();
    CheckLimits(numRows, nnz);
    if (numRows == 0 || nnz <= 1) {
        return true;
    }

    bool copied = false;
    const torch::Tensor bounds = ContiguousOrCopy(indptr, copied);
    const torch::Tensor columns = ContiguousOrCopy(indices, copied);
    torch::Tensor failure = torch::zeros({1}, indptr.options().dtype(at::kInt));

    // Take the stream only after the torch ops above: .stream() drains
    // torch_npu's host dispatch queue, while the raw AscendC launch bypasses
    // it. An implicit copy must also land before the kernel reads its inputs.
    const aclrtStream stream = c10_npu::getCurrentNPUStream(indices.get_device()).stream();
    if (copied) {
        c10_npu::npuSynchronizeDevice();
    }
    if (indices.scalar_type() == at::kInt) {
        LaunchTyped<int32_t>(stream, bounds, columns, failure, numRows, nnz);
    } else {
        LaunchTyped<int64_t>(stream, bounds, columns, failure, numRows, nnz);
    }
    // A host bool is the operator contract; this read-back is the required
    // synchronization and also keeps the temporary contiguous buffers alive
    // until the kernel has finished.
    return failure.item<int32_t>() == 0;
}

}  // namespace opsgnn
