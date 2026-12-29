/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csr_to_simple/op_host/csr_to_simple.h"

#include "csr_to_simple/op_kernel/arch35/csr_to_simple.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

#include "c10/core/DeviceGuard.h"
#include "common/aiv_launch_utils.h"
#include "common/csr_lookup_host.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

const char* const API_NAME = "csr_to_simple";

using Result = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

// One normalized input view: contiguous index arrays plus the optional edge ids
// aligned with the stored positions. `edgeIds` is present when the fill pass must
// scatter by edge id (a supplied data array, or the sorted original positions).
struct SimpleInputs {
    torch::Tensor indptr;
    torch::Tensor indices;
    std::optional<torch::Tensor> data;
    std::optional<torch::Tensor> edgeIds;
    bool hasData = false;
    bool hasEdgeIds = false;
    bool usedTemporary = false;
};

void CheckInputs(const torch::Tensor& indptr, const torch::Tensor& indices,
                 const std::optional<torch::Tensor>& data, bool& hasData)
{
    using csr_lookup::CheckIndexTensor;
    CheckIndexTensor(indptr, "indptr", API_NAME);
    CheckIndexTensor(indices, "indices", API_NAME);
    TORCH_CHECK(indptr.scalar_type() == indices.scalar_type(), API_NAME,
                ": indptr and indices must share one int32 or int64 dtype");
    TORCH_CHECK(indptr.device() == indices.device(), API_NAME,
                ": indptr and indices must be on the same NPU device");
    TORCH_CHECK(indptr.numel() >= 1, API_NAME, ": indptr must hold at least one boundary");
    hasData = data.has_value() && data->defined();
    if (!hasData) {
        return;
    }
    CheckIndexTensor(*data, "data", API_NAME);
    TORCH_CHECK(data->scalar_type() == indices.scalar_type(), API_NAME,
                ": data must share the int32/int64 dtype of indices");
    TORCH_CHECK(data->device() == indices.device(), API_NAME,
                ": data must be on the same NPU device as indices");
    TORCH_CHECK(!data->requires_grad(), API_NAME, ": autograd is not supported for data");
    TORCH_CHECK(data->numel() == indices.numel(), API_NAME,
                ": data must hold one value per stored entry, got ", data->numel(),
                " for ", indices.numel(), " entries");
}

void CheckLimits(int64_t numRows, int64_t nnz)
{
    TORCH_CHECK(numRows <= std::numeric_limits<int32_t>::max(), API_NAME,
                ": num_rows must not exceed INT32_MAX");
    TORCH_CHECK(nnz <= std::numeric_limits<int32_t>::max(), API_NAME,
                ": nnz must not exceed INT32_MAX");
}

// DGL limits num_cols to INT32_MAX; column ids must also be non-negative so the
// (row, column) sort key of the unsorted path cannot wrap or overlap two rows.
int64_t CheckColumnRange(const torch::Tensor& indices)
{
    const auto bounds = torch::stack({indices.min().to(at::kLong),
                                      indices.max().to(at::kLong)}).cpu().contiguous();
    const int64_t* values = bounds.data_ptr<int64_t>();
    TORCH_CHECK(values[0] >= 0, API_NAME, ": indices must be non-negative");
    TORCH_CHECK(values[1] < std::numeric_limits<int32_t>::max(), API_NAME,
                ": column id ", values[1], " must be smaller than INT32_MAX");
    return values[1];
}

// Stable order inside a duplicate (row, column) group is not observable: every
// edge of the group maps to the same output edge. A plain sort of the composite
// key therefore suffices and keeps the key in one int64 (both factors are at
// most INT32_MAX).
void SortRows(SimpleInputs& in, int64_t numRows, int64_t maxCol)
{
    const int64_t nnz = in.indices.numel();
    const int64_t radix = maxCol + 1;
    TORCH_CHECK(radix > 0 && numRows <= std::numeric_limits<int64_t>::max() / radix,
                API_NAME, ": matrix shape overflows the 64-bit sort key");
    const auto options = in.indices.options();
    const auto longOptions = options.dtype(at::kLong);
    const torch::Tensor degrees =
        (in.indptr.narrow(0, 1, numRows) - in.indptr.narrow(0, 0, numRows)).to(at::kLong);
    const torch::Tensor rowIds =
        torch::arange(numRows, longOptions).repeat_interleave(degrees);
    const torch::Tensor key = rowIds * radix + in.indices.to(at::kLong);
    TORCH_CHECK(rowIds.numel() == nnz, API_NAME, ": malformed CSR row boundaries");
    const auto sorted = torch::sort(key, /*dim=*/0, /*descending=*/false);
    const torch::Tensor perm = std::get<1>(sorted);
    torch::Tensor payload;
    if (in.hasData) {
        payload = in.data->contiguous();
    } else {
        payload = torch::arange(nnz, options);
    }
    in.indices = in.indices.index_select(0, perm);
    in.edgeIds = payload.index_select(0, perm);
    in.hasEdgeIds = true;
    in.usedTemporary = true;
}

SimpleInputs PrepareInputs(const torch::Tensor& indptr, const torch::Tensor& indices,
                          const std::optional<torch::Tensor>& data, bool hasData,
                          bool isSorted, int64_t numRows, int64_t maxCol)
{
    SimpleInputs in;
    in.hasData = hasData;
    in.indptr = indptr.contiguous();
    in.indices = indices.contiguous();
    in.usedTemporary = !indptr.is_contiguous() || !indices.is_contiguous();
    if (hasData) {
        in.data = data->contiguous();
        in.usedTemporary = in.usedTemporary || !data->is_contiguous();
    }
    if (!isSorted) {
        SortRows(in, numRows, maxCol);
    } else if (hasData) {
        in.edgeIds = in.data;
        in.hasEdgeIds = true;
    }
    return in;
}

Result EmptyResult(int64_t numRows, const torch::TensorOptions& options)
{
    return {torch::zeros({numRows + 1}, options), torch::empty({0}, options),
            torch::empty({0}, options), torch::empty({0}, options)};
}

uint32_t BlocksFor(int64_t numRows)
{
    const int64_t wanted =
        (numRows + CSR_TO_SIMPLE_SIMT_THREADS - 1) / CSR_TO_SIMPLE_SIMT_THREADS;
    return ops_gnn::sparse::ResolveAivCoreNum(
        static_cast<uint32_t>(std::max<int64_t>(wanted, 1)));
}

template <typename IdxT>
Result RunTyped(const SimpleInputs& in, int64_t numRows, int64_t nnz)
{
    const uint32_t blocks = BlocksFor(numRows);
    const uint32_t lanes = blocks * CSR_TO_SIMPLE_SIMT_THREADS;
    const auto options = in.indices.options();
    torch::Tensor outIndptr = torch::empty({numRows + 1}, options);
    torch::Tensor laneSums = torch::empty({static_cast<int64_t>(lanes)}, options);
    torch::Tensor edgeMap = in.hasData ? torch::full({nnz}, -1, options)
                                       : torch::empty({nnz}, options);
    const aclrtStream stream = c10_npu::getCurrentNPUStream(in.indices.get_device()).stream();
    if (in.usedTemporary) {
        c10_npu::npuSynchronizeDevice();
    }
    LaunchCsrToSimpleCount<IdxT>(blocks, stream, in.indptr.data_ptr<IdxT>(),
                                 in.indices.data_ptr<IdxT>(), outIndptr.data_ptr<IdxT>(),
                                 laneSums.data_ptr<IdxT>(), static_cast<uint32_t>(numRows),
                                 lanes);
    LaunchCsrToSimpleScan<IdxT>(stream, laneSums.data_ptr<IdxT>(), outIndptr.data_ptr<IdxT>(),
                                static_cast<uint32_t>(numRows), lanes);
    const int64_t unique = outIndptr.select(0, numRows).to(at::kLong).item<int64_t>();
    TORCH_CHECK(unique > 0 && unique <= nnz, API_NAME, ": invalid unique edge count ", unique);
    TORCH_CHECK(unique <= std::numeric_limits<int32_t>::max(), API_NAME,
                ": unique edge count exceeds INT32_MAX");
    torch::Tensor outIndices = torch::empty({unique}, options);
    torch::Tensor outCount = torch::empty({unique}, options);
    const IdxT* edgeIds = in.hasEdgeIds ? in.edgeIds->data_ptr<IdxT>() : nullptr;
    // Take the stream again after the edgeMap sentinel fill: the raw fill
    // launch bypasses torch_npu's dispatch queue and must follow that fill.
    const aclrtStream fillStream =
        c10_npu::getCurrentNPUStream(in.indices.get_device()).stream();
    LaunchCsrToSimpleFill<IdxT>(blocks, fillStream, in.indptr.data_ptr<IdxT>(),
                                in.indices.data_ptr<IdxT>(), edgeIds,
                                laneSums.data_ptr<IdxT>(), outIndptr.data_ptr<IdxT>(),
                                outIndices.data_ptr<IdxT>(), outCount.data_ptr<IdxT>(),
                                edgeMap.data_ptr<IdxT>(), static_cast<uint32_t>(numRows), lanes,
                                static_cast<uint32_t>(nnz), in.hasEdgeIds ? 1U : 0U);
    if (in.hasData) {
        TORCH_CHECK(!edgeMap.lt(0).any().item<bool>(), API_NAME,
                    ": data must be a permutation of [0, nnz)");
    } else {
        // The data-free path has no validation read after the fill launch.
        // `laneSums` is owned by this call and is still read by that
        // asynchronous kernel, so wait before the local tensor is released.
        c10_npu::npuSynchronizeDevice();
    }
    return {outIndptr, outIndices, outCount, edgeMap};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> Run(
    const torch::Tensor& indptr, const torch::Tensor& indices,
    const std::optional<torch::Tensor>& data, bool isSorted)
{
    bool hasData = false;
    CheckInputs(indptr, indices, data, hasData);
    c10::DeviceGuard guard(indices.device());
    csr_lookup::CheckCsrMetadata(indptr, indices, API_NAME);
    const int64_t numRows = indptr.numel() - 1;
    const int64_t nnz = indices.numel();
    CheckLimits(numRows, nnz);
    if (numRows == 0 || nnz == 0) {
        return EmptyResult(numRows, indices.options());
    }
    const int64_t maxCol = CheckColumnRange(indices);
    const SimpleInputs in =
        PrepareInputs(indptr, indices, data, hasData, isSorted, numRows, maxCol);
    if (indices.scalar_type() == at::kInt) {
        return RunTyped<int32_t>(in, numRows, nnz);
    }
    return RunTyped<int64_t>(in, numRows, nnz);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> CsrToSimple(
    const torch::Tensor& indptr, const torch::Tensor& indices,
    const std::optional<torch::Tensor>& data, bool isSorted)
{
    return Run(indptr, indices, data, isSorted);
}

}  // namespace opsgnn
