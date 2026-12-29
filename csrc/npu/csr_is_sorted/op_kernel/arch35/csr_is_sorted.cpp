/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) sortedness check of a CSR matrix.
//
// Row-major work gives every SIMT thread a disjoint set of rows; a hot row is
// still checked entirely by one thread, so matrices with a small row table and
// a very high average degree use an edge-major form instead (one thread per
// edge, finding its row by binary search), matching the adaptive split of the
// csr_to_coo kernel. Either form compares adjacent column ids directly; a
// violation sets the single failure flag with an atomic OR and the thread
// stops. The Host reads that one flag back, so a sorted matrix performs no
// atomics at all.
//
// Duplicates count as sorted: only indices[i - 1] > indices[i] fails. Empty
// rows and a graph with at most one stored entry are trivially sorted.

#include "csr_is_sorted/op_kernel/arch35/csr_is_sorted.h"

#include <cstdint>

#include "common/aiv_launch_utils.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_is_sorted.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// SIMT threads per AIV.
constexpr uint32_t kCsrIsSortedThreads = 256;
// Edge-major only pays off for a small row table with a very high average
// degree; the thresholds follow the csr_to_coo adaptive split.
constexpr int64_t kEdgeMajorMaxRows = 4096;
constexpr int64_t kEdgeMajorMinNnz = 4096;
constexpr int64_t kEdgeMajorMinDegree = 256;

template <typename IdT>
__simt_callee__ __aicore__ inline int64_t RowOfEdge(
    __gm__ const IdT* indptr, int64_t numRows, int64_t edge)
{
    int64_t lower = 0;
    int64_t upper = numRows;
    while (lower < upper) {
        const int64_t mid = lower + (upper - lower) / 2;
        if (static_cast<int64_t>(indptr[mid + 1]) <= edge) {
            lower = mid + 1;
        } else {
            upper = mid;
        }
    }
    return lower;
}

template <typename IdT>
__simt_callee__ __aicore__ inline bool RowIsSorted(
    __gm__ const IdT* indptr, __gm__ const IdT* indices, int64_t row)
{
    const int64_t begin = static_cast<int64_t>(indptr[row]);
    const int64_t end = static_cast<int64_t>(indptr[row + 1]);
    for (int64_t i = begin + 1; i < end; ++i) {
        if (indices[i - 1] > indices[i]) {
            return false;
        }
    }
    return true;
}

template <typename IdT, bool EdgeMajor>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrIsSortedThreads) void CsrIsSortedSimt(
    __gm__ const IdT* indptr, __gm__ const IdT* indices, __gm__ int32_t* failure,
    int64_t numRows, int64_t nnz)
{
    if (nnz <= 1) {
        return;
    }
    const int64_t threads = Simt::GetThreadNum();
    const int64_t stride = static_cast<int64_t>(Simt::GetBlockNum()) * threads;
    const int64_t start =
        static_cast<int64_t>(Simt::GetBlockIdx()) * threads + Simt::GetThreadIdx();
    if constexpr (EdgeMajor) {
        for (int64_t edge = start; edge < nnz; edge += stride) {
            const int64_t row = RowOfEdge<IdT>(indptr, numRows, edge);
            if (row < numRows) {
                const int64_t rowBegin = static_cast<int64_t>(indptr[row]);
                if (edge > rowBegin && indices[edge - 1] > indices[edge]) {
                    asc_atomic_or(failure, 1);
                    return;
                }
            }
        }
        return;
    }
    for (int64_t row = start; row < numRows; row += stride) {
        if (!RowIsSorted<IdT>(indptr, indices, row)) {
            asc_atomic_or(failure, 1);
            return;
        }
    }
}

template <typename IdT, bool EdgeMajor>
__attribute__((aiv)) __global__ __aicore__ void CsrIsSortedKernel(
    __gm__ const IdT* indptr, __gm__ const IdT* indices, __gm__ int32_t* failure,
    int64_t numRows, int64_t nnz)
{
    Simt::VF_CALL<CsrIsSortedSimt<IdT, EdgeMajor>>(
        Simt::Dim3{kCsrIsSortedThreads}, indptr, indices, failure, numRows, nnz);
}

bool UseEdgeMajor(int64_t numRows, int64_t nnz)
{
    if (numRows <= 0 || numRows > kEdgeMajorMaxRows || nnz < kEdgeMajorMinNnz) {
        return false;
    }
    return nnz >= numRows * kEdgeMajorMinDegree;
}

uint32_t BlocksFor(int64_t workItems)
{
    const uint64_t wanted =
        (static_cast<uint64_t>(workItems) + kCsrIsSortedThreads - 1) / kCsrIsSortedThreads;
    const uint32_t need = wanted > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(wanted);
    return ops_gnn::sparse::ResolveAivCoreNum(need);
}

}  // namespace

namespace opsgnn {

template <typename IdT>
void LaunchCsrIsSorted(aclrtStream stream, const IdT* indptr, const IdT* indices,
                       int32_t* failure, int64_t numRows, int64_t nnz)
{
    if (numRows <= 0) {
        return;
    }
    const bool edgeMajor = UseEdgeMajor(numRows, nnz);
    const uint32_t blocks = BlocksFor(edgeMajor ? nnz : numRows);
    if (edgeMajor) {
        CsrIsSortedKernel<IdT, true><<<blocks, nullptr, stream>>>(
            indptr, indices, failure, numRows, nnz);
    } else {
        CsrIsSortedKernel<IdT, false><<<blocks, nullptr, stream>>>(
            indptr, indices, failure, numRows, nnz);
    }
}

template void LaunchCsrIsSorted<int32_t>(aclrtStream, const int32_t*, const int32_t*, int32_t*,
                                         int64_t, int64_t);
template void LaunchCsrIsSorted<int64_t>(aclrtStream, const int64_t*, const int64_t*, int32_t*,
                                         int64_t, int64_t);

}  // namespace opsgnn
