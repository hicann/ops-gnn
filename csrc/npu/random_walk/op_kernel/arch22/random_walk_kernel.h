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

#include "kernel_operator.h"

#include "random_walk_tiling.h"

namespace opsgnn {

using namespace AscendC;

template <typename IndexT>
class KernelRandomWalk {
 public:
  __aicore__ inline void Init(GM_ADDR rowptr, GM_ADDR col, GM_ADDR start,
                              GM_ADDR random, GM_ADDR walks, GM_ADDR edgeIds,
                              GM_ADDR flags,
                              uint32_t n, uint32_t e, uint32_t s, uint32_t len,
                              uint32_t nodesPitch, uint32_t edgesPitch,
                              uint32_t walksPerCore, uint32_t phase,
                              uint32_t checkBlocks, float p, float q,
                              uint32_t outputMode, uint32_t writeEdges,
                              GM_ADDR workspace);

  __aicore__ inline void Process();

 private:
  template <bool Local>
  __aicore__ inline int64_t Rowptr(int64_t u) {
    return Local ? localRows.GetValue(u) : rp.GetValue(u);
  }
  template <bool Local>
  __aicore__ inline int64_t Column(int64_t edge) {
    return Local ? localCols.GetValue(edge) : ci.GetValue(edge);
  }
  template <bool Local>
  __aicore__ inline bool HasEdge(int64_t u, int64_t v) {
    for (int64_t i = Rowptr<Local>(u); i < Rowptr<Local>(u + 1); ++i)
      if (Column<Local>(i) == v) return true;
    return false;
  }
  template <bool Local>
  __aicore__ inline float Weight(int64_t previous, int64_t candidate) {
    if (candidate == previous) return returnWeight;
    return HasEdge<Local>(previous, candidate) ? 1.0f : farWeight;
  }
  __aicore__ inline bool UsePairs() {
    return outputMode && e == uint64_t(n) * 4 && n <= 1048576 && len >= 64 &&
        len % 2 == 0 && uint64_t(s) * len >= uint64_t(n) * 8;
  }
  __aicore__ inline GlobalTensor<int32_t> PairTable() {
    const uint32_t parts = e / 32768;
    const uint64_t prefix = 640 + nodesPitch + 80 * parts + 3 * (uint64_t(nodesPitch) + 640 * (parts + 1));
    GlobalTensor<int32_t> table;
    table.SetGlobalBuffer((__gm__ int32_t*)graphFlags.GetPhyAddr() + prefix, uint64_t(e) * 4);
    return table;
  }
  __aicore__ inline void CopyPairRange(uint32_t firstIdx, uint32_t lastIdx,
      __ubuf__ int32_t* __restrict__ receive, const __ubuf__ int32_t* __restrict__ selected,
      __gm__ int32_t* __restrict__ records) {
    if ASCEND_IS_AIV {
      uint32_t i = firstIdx;
      for (; i + 8 <= lastIdx; i += 8) {
        #pragma unroll
        for (uint32_t k = 0; k < 8; k++)
          copy_gm_to_ubuf(receive + (i + k) * 8, records + selected[i + k], 0, 1, 1, 0, 0);
      }
      for (; i < lastIdx; i++) copy_gm_to_ubuf(receive + i * 8, records + selected[i], 0, 1, 1, 0, 0);
    }
  }
  __aicore__ inline float RandomAt(uint32_t walk, uint32_t step) {
    if (outputMode != 3)
      return rnd.GetValue(outputMode ? uint64_t(step) * s + walk : uint64_t(walk) * len + step);
    uint32_t c0 = uint64_t(walk) * (len / 4) + step / 4, c1 = 0, c2 = fusedOffset0, c3 = fusedOffset1;
    uint32_t k0 = fusedSeed0, k1 = fusedSeed1;
    for (uint32_t round = 0; round < 10; round++) {
      const uint64_t a = uint64_t(c0) * 0xd2511f53U, b = uint64_t(c2) * 0xcd9e8d57U;
      c0 = uint32_t(b >> 32) ^ c1 ^ k0; c1 = uint32_t(b);
      c2 = uint32_t(a >> 32) ^ c3 ^ k1; c3 = uint32_t(a);
      k0 += 0x9e3779b9U; k1 += 0xbb67ae85U;
    }
    const uint32_t word = (step & 3) == 0 ? c0 : ((step & 3) == 1 ? c1 : ((step & 3) == 2 ? c2 : c3));
    return float(int32_t(word & 0x7fffffU)) * (1.0f / 8388608.0f);
  }

  __aicore__ inline void InitWalkBuffers();
  __aicore__ inline void RngXor(LocalTensor<int32_t> dst, LocalTensor<int32_t> left,
      LocalTensor<int32_t> right, LocalTensor<int32_t> tmp, uint32_t count);
  __aicore__ inline void RngMultiply(LocalTensor<int32_t> low, LocalTensor<int32_t> high,
      LocalTensor<int32_t> input, uint32_t multiplier, uint32_t count);
  __aicore__ inline void InitFlatRngIndices();
  template<bool Prefetch = false>
  __aicore__ inline void PhiloxRounds2To9(LocalTensor<int32_t> initial, LocalTensor<int32_t> state,
      uint32_t count, uint32_t calc, __ubuf__ int32_t* receive, const __ubuf__ int32_t* selected,
      __gm__ int32_t* records);
  template<bool Prefetch = false>
  __aicore__ inline void FillPhiloxTile(LocalTensor<float> out, uint32_t walk, uint32_t group,
      uint32_t count, __ubuf__ int32_t* receive = nullptr,
      const __ubuf__ int32_t* selected = nullptr, __gm__ int32_t* records = nullptr);
  __aicore__ inline void ProcessRandom();

  template <bool Uniform, bool Local, bool DegreeOne>
  __aicore__ inline int64_t PickWalkEdge(uint32_t walk, uint32_t step, int64_t current, int64_t previous);
  template <bool Uniform, bool Local, bool DegreeOne = false>
  __aicore__ inline void ProcessWalks();
  template <bool Local>
  __aicore__ inline int64_t PickUniformBatchEdge(int64_t u, float draw);
  template <bool Local>
  __aicore__ inline void RunUniformBatchTile(uint32_t base, uint32_t batch, uint32_t tile,
      uint32_t steps, int64_t* current, int64_t* selected);
  template <bool Local>
  __aicore__ inline void ProcessUniformBatch();
  template <bool Local, int32_t ConstantDegree>
  __aicore__ inline void RawStepTrusted(uint32_t batch, uint32_t steps, uint32_t tile, int32_t degree,
      int32_t* current, int32_t* chosen, __ubuf__ int32_t* offsetPtr, __ubuf__ int32_t* nodePtr,
      __ubuf__ int32_t* edgePtr, const __gm__ IndexT* columnPtr, __ubuf__ IndexT* localColumnPtr);
  template <bool Local>
  __aicore__ inline void RawStepChecked(uint32_t batch, uint32_t steps, uint32_t tile,
      int32_t* current, int32_t* chosen, __ubuf__ int32_t* offsetPtr, __ubuf__ int32_t* nodePtr,
      __ubuf__ int32_t* edgePtr, const __gm__ IndexT* columnPtr, __ubuf__ IndexT* localColumnPtr);
  __aicore__ inline void LoadUniformDrawTile(uint32_t base, uint32_t tile, uint32_t batch,
      uint32_t steps, const int32_t* current, __ubuf__ int32_t* nodePtr,
      LocalTensor<float>& randomTile);
  __aicore__ inline void StoreUniformTile(uint32_t base, uint32_t tile, uint32_t batch,
      uint32_t steps, LocalTensor<int32_t>& nodes, LocalTensor<int32_t>& edges);
  template <bool Local, bool Trusted = false, int32_t ConstantDegree = 0, bool FullBatch = false>
  __aicore__ inline void ProcessUniformRaw();
  __aicore__ inline void InitHybridIndices();
  __aicore__ inline void HybridStepGather(uint32_t batch, LocalTensor<int32_t>& selected,
      LocalTensor<int32_t>& output, LocalTensor<int32_t>& next, LocalTensor<uint32_t>& columnIndices);
  __aicore__ inline void HybridWriteTile(uint32_t base, uint32_t tile, uint32_t batch, uint32_t steps,
      uint32_t initial, LocalTensor<int32_t>& nodes, LocalTensor<int32_t>& edges,
      LocalTensor<int32_t>& output, LocalTensor<uint32_t>& indices, LocalTensor<uint32_t>& initialIndices);
  __aicore__ inline void ProcessUniformHybrid();
  template <bool Local>
  __aicore__ inline void DispatchWalks();

  __aicore__ inline void InitBuildPairsIndices(LocalTensor<int32_t>& indices,
      LocalTensor<int32_t>& metaIndices, LocalTensor<int32_t>& output, uint32_t B);
  __aicore__ inline void BuildPairs();
  __aicore__ inline void PairStepPrepareLookup(uint32_t base, uint32_t step, uint32_t count,
      LocalTensor<int32_t>& nodes, LocalTensor<int32_t>& edges, LocalTensor<float>& draws,
      LocalTensor<uint32_t>& indices);
  __aicore__ inline void PairStepDecodeTwo(uint32_t base, uint32_t step, uint32_t count,
      LocalTensor<int32_t>& nodes, LocalTensor<int32_t>& edges, LocalTensor<int32_t>& replies,
      LocalTensor<float>& draws, LocalTensor<uint32_t>& indices);
  __aicore__ inline void ProcessPairsFused();
  __aicore__ inline void ProcessPairs();
  __aicore__ inline void ProcessUniformColumns();
  __aicore__ inline void ProcessBandwidthProbe();
  __aicore__ inline void ProcessCheckRegular();
  __aicore__ inline bool CheckRegularDense(uint64_t begin, uint64_t end, uint32_t degree);
  __aicore__ inline bool CheckRegularScalar(uint64_t begin, uint64_t end, uint32_t degree);
  __aicore__ inline void LoadGraphFlagsAndSeed();
  __aicore__ inline void ProcessOutputMode();
  __aicore__ inline bool CheckIndexBounds(GlobalTensor<IndexT>& source, uint32_t size);

  TPipe pipe;
  static constexpr uint32_t kRngLanes = 1536;
  TBuf<QuePosition::VECCALC> rngStateBuffer, rngIndexBuffer;
  TQue<QuePosition::VECOUT, 2> rngOutQueue;
  static constexpr uint32_t kWalkBatch = 8;
  static constexpr uint32_t kStepTile = 64;
  static constexpr uint32_t kNodeTile = 80;
  static constexpr uint32_t kHybridBatch = 320;
  static constexpr uint32_t kHybridSteps = 16;
  static constexpr uint32_t kHybridNodePitch = 24;
  TBuf<QuePosition::VECCALC> rowBuffer, colBuffer, randomBuffer, nodeBuffer, edgeBuffer;
  TBuf<QuePosition::VECCALC> checkBuffer, shardBuffer, offsetBuffer, streamBuffer;
  TBuf<QuePosition::VECCALC> hybridRandomBuffer, hybridOffsetBuffer, hybridNodesBuffer;
  TBuf<QuePosition::VECCALC> hybridEdgesBuffer, hybridOutputBuffer, hybridIndicesBuffer, hybridStateBuffer;
  TBuf<QuePosition::VECCALC> boundsFloatBuffer, boundsWorkBuffer, boundsResultBuffer;
  LocalTensor<IndexT> localRows, localCols;
  GlobalTensor<IndexT> rp, ci, starts, walkGm, edgeGm;
  GlobalTensor<float> rnd;
  GlobalTensor<uint64_t> ciCache;
  GlobalTensor<int32_t> graphFlags;
  uint32_t n, e, s, len, nodesPitch, edgesPitch, first, last;
  float returnWeight, farWeight;
  uint32_t phase, checkBlocks, regularDegree, outputMode, walkSpan, writeEdges;
  uint32_t fusedSeed0, fusedSeed1, fusedOffset0, fusedOffset1;
  GM_ADDR shardWorkspace;
  bool uniform, localGraph, degreeOne, trustedGraph;
};

}  // namespace opsgnn

#include "random_walk_kernel_rng.h"
#include "random_walk_kernel_walks.h"
#include "random_walk_kernel_pairs.h"
