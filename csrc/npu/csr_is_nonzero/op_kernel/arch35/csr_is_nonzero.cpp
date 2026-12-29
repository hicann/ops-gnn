/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of CSRIsNonZero: one SIMT thread per
// (row, col) query. The thread reads the row range straight from `indptr` and
// scans `indices` for the queried column. A hit is written as 1 and every other
// query as 0, using the same 32/64-bit ID type as the CSR arrays. The batch
// kernel also backs the scalar API, which launches it with a one-query pair.

#include "csr_is_nonzero/op_kernel/arch35/csr_is_nonzero.h"

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_is_nonzero.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// Threads per AIV. One thread owns one query, so the grid is a flat query list
// strided by the launched block count.
constexpr uint32_t kCsrIsNonzeroThreads = 256;

template <typename IdT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrIsNonzeroThreads) void QuerySimt(
    __gm__ const IdT* indptr, __gm__ const IdT* indices, __gm__ const IdT* rows,
    __gm__ const IdT* cols, __gm__ IdT* out, uint32_t numRows, uint32_t nnz,
    uint32_t numQueries, uint32_t rowStride, uint32_t colStride)
{
    const int64_t threadCount = static_cast<int64_t>(blockDim.x);
    const int64_t blockCount = static_cast<int64_t>(gridDim.x);
    const int64_t global = static_cast<int64_t>(blockIdx.x) * threadCount +
                           static_cast<int64_t>(threadIdx.x);
    const int64_t stride = blockCount * threadCount;

    for (int64_t query = global; query < static_cast<int64_t>(numQueries); query += stride) {
        const int64_t row = static_cast<int64_t>(rows[rowStride == 0 ? 0 : query]);
        const int64_t col = static_cast<int64_t>(cols[colStride == 0 ? 0 : query]);
        IdT hit = 0;
        if (row >= 0 && row < static_cast<int64_t>(numRows)) {
            int64_t begin = static_cast<int64_t>(indptr[row]);
            int64_t end = static_cast<int64_t>(indptr[row + 1]);
            if (begin < 0) {
                begin = 0;
            }
            if (end > static_cast<int64_t>(nnz)) {
                end = static_cast<int64_t>(nnz);
            }
            for (; begin < end; ++begin) {
                if (static_cast<int64_t>(indices[begin]) == col) {
                    hit = 1;
                    break;
                }
            }
        }
        out[query] = hit;
    }
}

template <typename IdT>
__attribute__((aiv)) __global__ __aicore__ void CsrIsNonzeroKernel(
    __gm__ const IdT* indptr, __gm__ const IdT* indices, __gm__ const IdT* rows,
    __gm__ const IdT* cols, __gm__ IdT* out, uint32_t numRows, uint32_t nnz,
    uint32_t numQueries, uint32_t rowStride, uint32_t colStride)
{
    asc_vf_call<QuerySimt<IdT>>(dim3{kCsrIsNonzeroThreads}, indptr, indices, rows, cols, out,
                                numRows, nnz, numQueries, rowStride, colStride);
}

}  // namespace

namespace opsgnn {

template <typename IdT>
void LaunchCsrIsNonzero(uint32_t blocks, aclrtStream stream, const IdT* indptr,
                        const IdT* indices, const IdT* rows, const IdT* cols, IdT* out,
                        uint32_t numRows, uint32_t nnz, uint32_t numQueries, uint32_t rowStride,
                        uint32_t colStride)
{
    CsrIsNonzeroKernel<IdT><<<blocks, nullptr, stream>>>(
        indptr, indices, rows, cols, out, numRows, nnz, numQueries, rowStride, colStride);
}

template void LaunchCsrIsNonzero<int32_t>(uint32_t, aclrtStream, const int32_t*, const int32_t*,
                                          const int32_t*, const int32_t*, int32_t*, uint32_t,
                                          uint32_t, uint32_t, uint32_t, uint32_t);
template void LaunchCsrIsNonzero<int64_t>(uint32_t, aclrtStream, const int64_t*, const int64_t*,
                                          const int64_t*, const int64_t*, int64_t*, uint32_t,
                                          uint32_t, uint32_t, uint32_t, uint32_t);

}  // namespace opsgnn
