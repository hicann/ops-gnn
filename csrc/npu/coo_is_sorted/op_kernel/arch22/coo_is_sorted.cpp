/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "coo_is_sorted/op_kernel/arch22/coo_is_sorted.h"

#include <cstdint>

#include "common/aiv_launch_utils.h"
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/coo_is_sorted.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace {

using namespace AscendC;
using opsgnn::kColSortedBit;
using opsgnn::kCooIsSortedFlagStride;
using opsgnn::kRowSortedBit;

constexpr uint64_t kPairsPerBlock = 1024;
constexpr uint32_t kMaxBlocks = 0xffffffffU;
constexpr uint32_t kChunkPairs = 1023;
constexpr uint32_t kChunkEdges = kChunkPairs + 1;
constexpr int32_t kEventId = EVENT_ID0;

template <HardEvent Event>
__aicore__ inline void Sync()
{
    SetFlag<Event>(kEventId);
    WaitFlag<Event>(kEventId);
}

// Each block checks its own contiguous pair range and publishes one packed
// flag: bit 0 = rows non-decreasing, bit 1 = cols non-decreasing inside equal
// rows. A row violation already implies the whole COO is unsorted, so the scan
// stops there; a col violation must keep scanning for a later row violation.
// Edges are staged into UB with DataCopyPad in chunks so the scan reads UB
// instead of issuing scalar GM loads per pair. The flag is staged in UB and
// written with DataCopyPad into a per-block slot padded to one 64-byte cache
// line (S_MTE3/MTE3_S order the scalar write and the copy).
template <typename T>
class CooIsSortedKernel {
public:
    __aicore__ inline void Init(__gm__ const T* cooRow, __gm__ const T* cooCol, __gm__ int32_t* flags, int64_t nnz,
                                uint32_t flagBlocks, AscendC::TPipe* pipe)
    {
        rowGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cooRow), nnz);
        colGm_.SetGlobalBuffer(const_cast<__gm__ T*>(cooCol), nnz);
        flagsGm_.SetGlobalBuffer(flags, static_cast<int64_t>(flagBlocks) * kCooIsSortedFlagStride);
        pipe->InitBuffer(rowBuf_, kChunkEdges * sizeof(T));
        pipe->InitBuffer(colBuf_, kChunkEdges * sizeof(T));
        pipe->InitBuffer(flagBuf_, kCooIsSortedFlagStride * sizeof(int32_t));
        nnz_ = nnz;
    }

    __aicore__ inline void Process()
    {
        const uint32_t launched = AscendC::GetBlockNum();
        const int64_t blocks = launched == 0 ? 1 : static_cast<int64_t>(launched);
        const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        const int64_t pairs = nnz_ > 1 ? nnz_ - 1 : 0;
        const int64_t begin = blockIdx * pairs / blocks;
        const int64_t end = (blockIdx + 1) * pairs / blocks;
        bool rowOk = true;
        bool colOk = true;
        for (int64_t pairPos = begin; rowOk && pairPos < end;) {
            const int64_t remain = end - pairPos;
            const uint32_t count = static_cast<uint32_t>(remain < kChunkPairs ? remain : kChunkPairs);
            LoadChunk(pairPos, count + 1);
            ScanChunk(count, rowOk, colOk);
            Sync<AscendC::HardEvent::S_MTE2>();
            pairPos += count;
        }
        const int32_t packed = (rowOk ? kRowSortedBit : 0) | (colOk ? kColSortedBit : 0);
        StoreFlag(blockIdx, packed);
    }

private:
    __aicore__ inline void LoadChunk(int64_t offset, uint32_t edgeCount)
    {
        AscendC::LocalTensor<T> rowTile = rowBuf_.Get<T>();
        AscendC::LocalTensor<T> colTile = colBuf_.Get<T>();
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(edgeCount * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(rowTile, rowGm_[offset], params, pad);
        AscendC::DataCopyPad(colTile, colGm_[offset], params, pad);
        Sync<AscendC::HardEvent::MTE2_S>();
    }

    __aicore__ inline void ScanChunk(uint32_t pairCount, bool& rowOk, bool& colOk)
    {
        AscendC::LocalTensor<T> rowTile = rowBuf_.Get<T>();
        AscendC::LocalTensor<T> colTile = colBuf_.Get<T>();
        T rowPrev = rowTile.GetValue(0);
        T colPrev = 0;
        bool colValid = false;
        for (uint32_t i = 0; i < pairCount; ++i) {
            const T rowNext = rowTile.GetValue(i + 1);
            if (rowPrev > rowNext) {
                rowOk = false;
                colOk = false;
                return;
            }
            if (rowPrev == rowNext) {
                if (!colValid) {
                    colPrev = colTile.GetValue(i);
                    colValid = true;
                }
                const T colNext = colTile.GetValue(i + 1);
                if (colPrev > colNext) {
                    colOk = false;
                }
                colPrev = colNext;
            } else {
                colValid = false;
            }
            rowPrev = rowNext;
        }
    }

    __aicore__ inline void StoreFlag(int64_t blockIdx, int32_t packed)
    {
        AscendC::LocalTensor<int32_t> tile = flagBuf_.Get<int32_t>();
        tile.SetValue(0, packed);
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(flagsGm_[blockIdx * static_cast<int64_t>(kCooIsSortedFlagStride)], tile, params);
        Sync<AscendC::HardEvent::MTE3_S>();
    }

    GlobalTensor<T> rowGm_;
    GlobalTensor<T> colGm_;
    GlobalTensor<int32_t> flagsGm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> colBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> flagBuf_;
    int64_t nnz_ = 0;
};

template <typename T>
__aicore__ inline void CooIsSortedEntry(__gm__ const T* cooRow, __gm__ const T* cooCol, __gm__ int32_t* flags,
                                        int64_t nnz, uint32_t flagBlocks)
{
    AscendC::TPipe pipe;
    CooIsSortedKernel<T> kernel;
    kernel.Init(cooRow, cooCol, flags, nnz, flagBlocks, &pipe);
    kernel.Process();
}

}  // namespace

extern "C" __global__ __aicore__ void coo_is_sorted_int32(__gm__ const int32_t* cooRow, __gm__ const int32_t* cooCol,
                                                          __gm__ int32_t* flags, int64_t nnz, uint32_t flagBlocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CooIsSortedEntry<int32_t>(cooRow, cooCol, flags, nnz, flagBlocks);
}

extern "C" __global__ __aicore__ void coo_is_sorted_int64(__gm__ const int64_t* cooRow, __gm__ const int64_t* cooCol,
                                                          __gm__ int32_t* flags, int64_t nnz, uint32_t flagBlocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    CooIsSortedEntry<int64_t>(cooRow, cooCol, flags, nnz, flagBlocks);
}

namespace opsgnn {

uint32_t CooIsSortedBlockCount(int64_t nnz)
{
    const uint64_t pairs = nnz > 1 ? static_cast<uint64_t>(nnz - 1) : 0;
    const uint64_t wanted = pairs == 0 ? 0 : (pairs + kPairsPerBlock - 1) / kPairsPerBlock;
    const uint64_t capped = wanted < pairs ? wanted : pairs;
    const uint32_t bounded = capped > kMaxBlocks ? kMaxBlocks : static_cast<uint32_t>(capped);
    return ops_gnn::sparse::ResolveAivCoreNum(bounded);
}

void CooIsSorted(const void* row, const void* col, void* flags, int64_t nnz, uint32_t blocks, bool is64,
                 aclrtStream stream)
{
    if (is64) {
        coo_is_sorted_int64<<<blocks, nullptr, stream>>>(
            static_cast<const int64_t*>(row), static_cast<const int64_t*>(col), static_cast<int32_t*>(flags), nnz,
            blocks);
    } else {
        coo_is_sorted_int32<<<blocks, nullptr, stream>>>(
            static_cast<const int32_t*>(row), static_cast<const int32_t*>(col), static_cast<int32_t*>(flags), nnz,
            blocks);
    }
}

}  // namespace opsgnn
