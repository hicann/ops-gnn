/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of CSRToSimple. Rows are pre-sorted
// upstream (or by the host's NPU sort). Each SIMT lane owns a contiguous stripe
// of rows, which gives a three-pass pipeline:
//
//   count -- count distinct columns of every row and publish each lane's total;
//   scan  -- one thread scans the lane totals into lane bases and the final U;
//   fill  -- emit the unique columns, duplicate counts and the old-to-new edge
//            map, adding each lane base to the row offsets written by count.
//
// If a row's columns are not sorted and the host was told `is_sorted=True`, the
// adjacent-column comparison silently keeps repeated columns; the flag is a
// caller assertion, exactly like DGL's `CSRMatrix.sorted`.

#include "csr_to_simple/op_kernel/arch35/csr_to_simple.h"

#include "common/simt_utils.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_to_simple.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

constexpr uint32_t kThreads = opsgnn::CSR_TO_SIMPLE_SIMT_THREADS;

template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) void CountSimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ IdxT* outIndptr,
    __gm__ IdxT* laneSums, uint32_t numRows, uint32_t lanes)
{
    uint32_t lane = 0;
    if (!opsgnn::simt::LaneOfGrid<kThreads>(lane)) {
        return;
    }
    const opsgnn::simt::LaneStripe stripe = opsgnn::simt::StripeOf(lane, lanes, numRows);
    IdxT running = 0;
    for (uint32_t row = stripe.begin; row < stripe.end; ++row) {
        const IdxT begin = indptr[row];
        const IdxT end = indptr[row + 1];
        IdxT uniqueCount = 0;
        for (int64_t pos = static_cast<int64_t>(begin); pos < static_cast<int64_t>(end); ++pos) {
            if (pos == static_cast<int64_t>(begin) || indices[pos] != indices[pos - 1]) {
                ++uniqueCount;
            }
        }
        outIndptr[row] = running;
        running += uniqueCount;
    }
    laneSums[lane] = running;
}

template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) void ScanSimt(
    __gm__ IdxT* laneSums, __gm__ IdxT* outIndptr, uint32_t numRows, uint32_t lanes)
{
    if (threadIdx.x != 0) {
        return;
    }
    IdxT running = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const IdxT sum = laneSums[lane];
        laneSums[lane] = running;
        running += sum;
    }
    outIndptr[numRows] = running;
}

template <typename IdxT>
__simt_callee__ __aicore__ inline void FillRow(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* edgeIds,
    __gm__ IdxT* outIndptr, __gm__ IdxT* outIndices, __gm__ IdxT* outCount,
    __gm__ IdxT* edgeMap, uint32_t row, IdxT laneBase, uint32_t nnz, uint32_t hasEdgeIds)
{
    const IdxT begin = indptr[row];
    const IdxT end = indptr[row + 1];
    const IdxT base = laneBase + outIndptr[row];
    outIndptr[row] = base;
    IdxT previous = 0;
    IdxT groupCount = 0;
    IdxT newId = 0;
    IdxT unique = 0;
    for (int64_t pos = static_cast<int64_t>(begin); pos < static_cast<int64_t>(end); ++pos) {
        const IdxT col = indices[pos];
        if (pos == static_cast<int64_t>(begin) || col != previous) {
            if (pos != static_cast<int64_t>(begin)) {
                outCount[base + unique - 1] = groupCount;
            }
            previous = col;
            outIndices[base + unique] = col;
            newId = base + unique;
            ++unique;
            groupCount = 0;
        }
        ++groupCount;
        if (hasEdgeIds == 0) {
            edgeMap[pos] = newId;
        } else {
            const int64_t eid = static_cast<int64_t>(edgeIds[pos]);
            if (eid >= 0 && eid < static_cast<int64_t>(nnz)) {
                edgeMap[eid] = newId;
            }
        }
    }
    if (end > begin) {
        outCount[base + unique - 1] = groupCount;
    }
}

template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) void FillSimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* edgeIds,
    __gm__ const IdxT* laneSums, __gm__ IdxT* outIndptr, __gm__ IdxT* outIndices,
    __gm__ IdxT* outCount, __gm__ IdxT* edgeMap, uint32_t numRows, uint32_t lanes,
    uint32_t nnz, uint32_t hasEdgeIds)
{
    uint32_t lane = 0;
    if (!opsgnn::simt::LaneOfGrid<kThreads>(lane)) {
        return;
    }
    const opsgnn::simt::LaneStripe stripe = opsgnn::simt::StripeOf(lane, lanes, numRows);
    const IdxT laneBase = laneSums[lane];
    for (uint32_t row = stripe.begin; row < stripe.end; ++row) {
        FillRow<IdxT>(indptr, indices, edgeIds, outIndptr, outIndices, outCount, edgeMap,
                      row, laneBase, nnz, hasEdgeIds);
    }
}

template <typename IdxT>
__attribute__((aiv)) __global__ __aicore__ void CsrToSimpleCountKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ IdxT* outIndptr,
    __gm__ IdxT* laneSums, uint32_t numRows, uint32_t lanes)
{
    asc_vf_call<CountSimt<IdxT>>(dim3{kThreads}, indptr, indices,
                                 outIndptr, laneSums, numRows, lanes);
}

template <typename IdxT>
__attribute__((aiv)) __global__ __aicore__ void CsrToSimpleScanKernel(
    __gm__ IdxT* laneSums, __gm__ IdxT* outIndptr, uint32_t numRows, uint32_t lanes)
{
    asc_vf_call<ScanSimt<IdxT>>(dim3{kThreads}, laneSums, outIndptr,
                                numRows, lanes);
}

template <typename IdxT>
__attribute__((aiv)) __global__ __aicore__ void CsrToSimpleFillKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* edgeIds,
    __gm__ const IdxT* laneSums, __gm__ IdxT* outIndptr, __gm__ IdxT* outIndices,
    __gm__ IdxT* outCount, __gm__ IdxT* edgeMap, uint32_t numRows, uint32_t lanes,
    uint32_t nnz, uint32_t hasEdgeIds)
{
    asc_vf_call<FillSimt<IdxT>>(dim3{kThreads}, indptr, indices, edgeIds,
                                laneSums, outIndptr, outIndices, outCount, edgeMap, numRows,
                                lanes, nnz, hasEdgeIds);
}

}  // namespace

namespace opsgnn {

template <typename IdxT>
void LaunchCsrToSimpleCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                            const IdxT* indices, IdxT* outIndptr, IdxT* laneSums,
                            uint32_t numRows, uint32_t lanes)
{
    CsrToSimpleCountKernel<IdxT><<<blocks, nullptr, stream>>>(
        indptr, indices, outIndptr, laneSums, numRows, lanes);
}

template <typename IdxT>
void LaunchCsrToSimpleScan(aclrtStream stream, IdxT* laneSums, IdxT* outIndptr,
                           uint32_t numRows, uint32_t lanes)
{
    CsrToSimpleScanKernel<IdxT><<<1, nullptr, stream>>>(laneSums, outIndptr, numRows, lanes);
}

template <typename IdxT>
void LaunchCsrToSimpleFill(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                           const IdxT* indices, const IdxT* edgeIds, IdxT* laneSums,
                           IdxT* outIndptr, IdxT* outIndices, IdxT* outCount,
                           IdxT* edgeMap, uint32_t numRows, uint32_t lanes, uint32_t nnz,
                           uint32_t hasEdgeIds)
{
    CsrToSimpleFillKernel<IdxT><<<blocks, nullptr, stream>>>(
        indptr, indices, edgeIds, laneSums, outIndptr, outIndices, outCount, edgeMap,
        numRows, lanes, nnz, hasEdgeIds);
}

template void LaunchCsrToSimpleCount<int32_t>(uint32_t, aclrtStream, const int32_t*,
                                              const int32_t*, int32_t*, int32_t*, uint32_t,
                                              uint32_t);
template void LaunchCsrToSimpleCount<int64_t>(uint32_t, aclrtStream, const int64_t*,
                                              const int64_t*, int64_t*, int64_t*, uint32_t,
                                              uint32_t);
template void LaunchCsrToSimpleScan<int32_t>(aclrtStream, int32_t*, int32_t*, uint32_t,
                                             uint32_t);
template void LaunchCsrToSimpleScan<int64_t>(aclrtStream, int64_t*, int64_t*, uint32_t,
                                             uint32_t);
template void LaunchCsrToSimpleFill<int32_t>(uint32_t, aclrtStream, const int32_t*,
                                             const int32_t*, const int32_t*, int32_t*, int32_t*,
                                             int32_t*, int32_t*, int32_t*, uint32_t, uint32_t,
                                             uint32_t, uint32_t);
template void LaunchCsrToSimpleFill<int64_t>(uint32_t, aclrtStream, const int64_t*,
                                             const int64_t*, const int64_t*, int64_t*, int64_t*,
                                             int64_t*, int64_t*, int64_t*, uint32_t, uint32_t,
                                             uint32_t, uint32_t);

}  // namespace opsgnn
