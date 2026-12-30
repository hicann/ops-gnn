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

namespace opsgnn {

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::InitWalkBuffers() {
  if (phase == 0) {
    pipe.InitBuffer(checkBuffer, 512 * sizeof(IndexT));
    if constexpr (sizeof(IndexT) == 4) {
      pipe.InitBuffer(boundsFloatBuffer, 1024 * sizeof(float));
      pipe.InitBuffer(boundsWorkBuffer, 512 * sizeof(float));
      pipe.InitBuffer(boundsResultBuffer, 8 * sizeof(float));
    }
  }
  if (uniform) {
    pipe.InitBuffer(randomBuffer, kWalkBatch * kStepTile * sizeof(float));
    pipe.InitBuffer(nodeBuffer, kWalkBatch * kNodeTile * sizeof(IndexT));
    pipe.InitBuffer(edgeBuffer, kWalkBatch * kStepTile * sizeof(IndexT));
    if constexpr (sizeof(IndexT) == 4) pipe.InitBuffer(offsetBuffer, kWalkBatch * kStepTile * sizeof(int32_t));
  }
  if constexpr (sizeof(IndexT) == 4) {
    if (uniform && phase == 2 && !localGraph) {
      pipe.InitBuffer(hybridRandomBuffer, kHybridBatch * kHybridSteps * 4);
      pipe.InitBuffer(hybridOffsetBuffer, kHybridBatch * kHybridSteps * 4);
      pipe.InitBuffer(hybridNodesBuffer, kHybridBatch * kHybridNodePitch * 4);
      pipe.InitBuffer(hybridEdgesBuffer, kHybridBatch * kHybridSteps * 4);
      pipe.InitBuffer(hybridOutputBuffer, kHybridBatch * kHybridNodePitch * 4);
      pipe.InitBuffer(hybridIndicesBuffer, kHybridBatch * (kHybridSteps + kHybridNodePitch) * 4);
      pipe.InitBuffer(hybridStateBuffer, kHybridBatch * 4 * 4);
    }
  }
  if (localGraph) {
    const uint32_t elemPerLine = 32 / sizeof(IndexT);
    pipe.InitBuffer(rowBuffer, ((n + 1 + elemPerLine - 1) / elemPerLine * elemPerLine) * sizeof(IndexT));
    pipe.InitBuffer(colBuffer, ((e + elemPerLine - 1) / elemPerLine * elemPerLine + elemPerLine) * sizeof(IndexT));
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::Init(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR start, GM_ADDR random, GM_ADDR walks,
    GM_ADDR edgeIds, GM_ADDR flags, uint32_t n, uint32_t e, uint32_t s, uint32_t len,
    uint32_t nodesPitch, uint32_t edgesPitch, uint32_t walksPerCore, uint32_t phase,
    uint32_t checkBlocks, float p, float q, uint32_t outputMode, uint32_t writeEdges,
    GM_ADDR workspace) {
  this->n = n; this->e = e; this->s = s; this->len = len;
  this->phase = phase; this->checkBlocks = checkBlocks; this->outputMode = outputMode;
  this->writeEdges = writeEdges;
  this->walkSpan = walksPerCore; this->shardWorkspace = workspace;
  this->degreeOne = false; this->regularDegree = 0; this->trustedGraph = false;
  this->nodesPitch = nodesPitch; this->edgesPitch = edgesPitch;
  this->first = GetBlockIdx() * walksPerCore;
  this->last = first + walksPerCore < s ? first + walksPerCore : s;
  this->uniform = p == 1.0f && q == 1.0f;
  this->localGraph = n <= 4096 && e <= 8192 && len >= 8;
  this->returnWeight = 1.0f / p; this->farWeight = 1.0f / q;
  rp.SetGlobalBuffer((__gm__ IndexT*)rowptr, n + 1);
  ci.SetGlobalBuffer((__gm__ IndexT*)col, e);
  ciCache.SetGlobalBuffer((__gm__ uint64_t*)col);
  starts.SetGlobalBuffer((__gm__ IndexT*)start, s);
  rnd.SetGlobalBuffer((__gm__ float*)random, static_cast<uint64_t>(s) * len);
  walkGm.SetGlobalBuffer((__gm__ IndexT*)walks, static_cast<uint64_t>(outputMode ? len + 1 : s) * nodesPitch);
  edgeGm.SetGlobalBuffer((__gm__ IndexT*)edgeIds, static_cast<uint64_t>(outputMode ? len : s) * edgesPitch);
  graphFlags.SetGlobalBuffer((__gm__ int32_t*)flags, 640);
  if (phase == 4) {
    if (outputMode == 3) { pipe.InitBuffer(rngStateBuffer, 32); return; }
    pipe.InitBuffer(rngStateBuffer, 10 * kRngLanes * 4);
    pipe.InitBuffer(rngOutQueue, 2, 4 * kRngLanes * 4);
    if (!outputMode) pipe.InitBuffer(rngIndexBuffer, 4 * kRngLanes * 4);
    return;
  }
  if (outputMode && phase != 0) {
    if (outputMode == 3 && phase == 2) {
      pipe.InitBuffer(rngStateBuffer, 10 * kRngLanes * 4);
      pipe.InitBuffer(rngOutQueue, 2, 4 * kRngLanes * 4);
      pipe.InitBuffer(shardBuffer, 12 * kRngLanes * 4);
      return;
    }
    pipe.InitBuffer(shardBuffer, 163840);
    return;
  }
  if (phase == 3) { pipe.InitBuffer(streamBuffer, 16384 * sizeof(IndexT)); return; }
  InitWalkBuffers();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::RngXor(
    LocalTensor<int32_t> dst, LocalTensor<int32_t> left,
    LocalTensor<int32_t> right, LocalTensor<int32_t> tmp, uint32_t count) {
  Or(tmp.ReinterpretCast<uint16_t>(), left.ReinterpretCast<uint16_t>(),
     right.ReinterpretCast<uint16_t>(), count * 2);
  And(dst.ReinterpretCast<uint16_t>(), left.ReinterpretCast<uint16_t>(),
      right.ReinterpretCast<uint16_t>(), count * 2);
  PipeBarrier<PIPE_V>();
  Sub(dst, tmp, dst, count);
  PipeBarrier<PIPE_V>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::RngMultiply(
    LocalTensor<int32_t> low, LocalTensor<int32_t> high,
    LocalTensor<int32_t> input, uint32_t multiplier, uint32_t count) {
  auto state = rngStateBuffer.Get<int32_t>();
  auto lo = state[4 * kRngLanes], hi = state[5 * kRngLanes];
  auto mid = state[6 * kRngLanes], carry = state[7 * kRngLanes], mask = state[8 * kRngLanes];
  const int32_t ml = static_cast<int32_t>(multiplier & 65535U);
  const int32_t mh = static_cast<int32_t>(multiplier >> 16);
  And(lo.ReinterpretCast<uint16_t>(), input.ReinterpretCast<uint16_t>(),
      mask.ReinterpretCast<uint16_t>(), count * 2);
  ShiftRight(hi.ReinterpretCast<uint32_t>(), input.ReinterpretCast<uint32_t>(), 16U, count); PipeBarrier<PIPE_V>();
  Muls(carry, lo, ml, count); Muls(mid, lo, mh, count); PipeBarrier<PIPE_V>();
  ShiftRight(carry.ReinterpretCast<uint32_t>(), carry.ReinterpretCast<uint32_t>(), 16U, count); PipeBarrier<PIPE_V>();
  Add(mid, mid, carry, count); PipeBarrier<PIPE_V>();
  ShiftRight(high.ReinterpretCast<uint32_t>(), mid.ReinterpretCast<uint32_t>(), 16U, count);
  And(carry.ReinterpretCast<uint16_t>(), mid.ReinterpretCast<uint16_t>(),
      mask.ReinterpretCast<uint16_t>(), count * 2); PipeBarrier<PIPE_V>();
  Muls(mid, hi, ml, count); PipeBarrier<PIPE_V>();
  Add(mid, mid, carry, count); Muls(carry, hi, mh, count); PipeBarrier<PIPE_V>();
  ShiftRight(mid.ReinterpretCast<uint32_t>(), mid.ReinterpretCast<uint32_t>(), 16U, count); PipeBarrier<PIPE_V>();
  Add(high, high, mid, count); PipeBarrier<PIPE_V>();
  Add(high, high, carry, count);
  Muls(low, input, static_cast<int32_t>(multiplier), count); PipeBarrier<PIPE_V>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::InitFlatRngIndices() {
  auto state = rngStateBuffer.Get<int32_t>();
  auto packedIndices = rngIndexBuffer.Get<uint32_t>();
  auto row = state, mask = state[4 * kRngLanes];
  CreateVecIndex(packedIndices.ReinterpretCast<int32_t>(), int32_t(0), 4 * kRngLanes);
  Duplicate(mask, int32_t(3), 4 * kRngLanes); PipeBarrier<PIPE_V>();
  ShiftRight(row.ReinterpretCast<uint32_t>(), packedIndices, 2U, 4 * kRngLanes);
  And(packedIndices.ReinterpretCast<uint16_t>(), packedIndices.ReinterpretCast<uint16_t>(),
      mask.ReinterpretCast<uint16_t>(), 8 * kRngLanes); PipeBarrier<PIPE_V>();
  Muls(row, row, int32_t(4), 4 * kRngLanes);
  Muls(packedIndices.ReinterpretCast<int32_t>(), packedIndices.ReinterpretCast<int32_t>(),
       int32_t(kRngLanes * 4), 4 * kRngLanes); PipeBarrier<PIPE_V>();
  Add(packedIndices.ReinterpretCast<int32_t>(), packedIndices.ReinterpretCast<int32_t>(),
      row, 4 * kRngLanes); PipeBarrier<PIPE_ALL>();
}

template <typename IndexT>
template <bool Prefetch>
__aicore__ inline void KernelRandomWalk<IndexT>::PhiloxRounds2To9(
    LocalTensor<int32_t> initial, LocalTensor<int32_t> state, uint32_t count, uint32_t calc,
    __ubuf__ int32_t* receive, const __ubuf__ int32_t* selected, __gm__ int32_t* records) {
  auto tmp = state[4 * kRngLanes], key = state[5 * kRngLanes], maskFloat = state[9 * kRngLanes];
  uint32_t k0 = fusedSeed0 + 2U * 0x9e3779b9U, k1 = fusedSeed1 + 2U * 0xbb67ae85U;
  for (uint32_t round = 2; round < 10; ++round) {
    auto src = (round & 1) ? state : initial;
    auto dst = (round & 1) ? initial : state;
    RngMultiply(dst[3 * kRngLanes], dst[2 * kRngLanes], src, 0xd2511f53U, calc);
    RngMultiply(dst[kRngLanes], dst, src[2 * kRngLanes], 0xcd9e8d57U, calc);
    RngXor(dst, dst, src[kRngLanes], tmp, calc);
    Duplicate(key, static_cast<int32_t>(k0), calc); PipeBarrier<PIPE_V>();
    RngXor(dst, dst, key, tmp, calc);
    RngXor(dst[2 * kRngLanes], dst[2 * kRngLanes], src[3 * kRngLanes], tmp, calc);
    Duplicate(key, static_cast<int32_t>(k1), calc); PipeBarrier<PIPE_V>();
    RngXor(dst[2 * kRngLanes], dst[2 * kRngLanes], key, tmp, calc);
    if constexpr (Prefetch) CopyPairRange(count * round / 10, count * (round + 1) / 10, receive, selected, records);
    k0 += 0x9e3779b9U; k1 += 0xbb67ae85U;
  }
  for (uint32_t word = 0; word < 4; ++word) {
    auto values = initial[word * kRngLanes];
    And(values.ReinterpretCast<uint16_t>(), values.ReinterpretCast<uint16_t>(),
        maskFloat.ReinterpretCast<uint16_t>(), calc * 2); PipeBarrier<PIPE_V>();
    Adds(values, values, 0x3f800000, calc); PipeBarrier<PIPE_V>();
    Adds(values.ReinterpretCast<float>(), values.ReinterpretCast<float>(), -1.0f, calc);
  }
}

template <typename IndexT>
template <bool Prefetch>
__aicore__ inline void KernelRandomWalk<IndexT>::FillPhiloxTile(
    LocalTensor<float> out, uint32_t walk, uint32_t group, uint32_t count,
    __ubuf__ int32_t* receive, const __ubuf__ int32_t* selected, __gm__ int32_t* records) {
  const uint32_t calc = (count + 63) / 64 * 64;
  const uint64_t constantB = uint64_t(fusedOffset0) * 0xcd9e8d57U;
  const uint32_t nextC0 = uint32_t(constantB >> 32) ^ fusedSeed0;
  const uint64_t constantA = uint64_t(nextC0) * 0xd2511f53U;
  const uint32_t round0Key = fusedOffset1 ^ fusedSeed1;
  const uint32_t round1Key0 = uint32_t(constantB) ^ (fusedSeed0 + 0x9e3779b9U);
  const uint32_t round1Key1 = uint32_t(constantA >> 32) ^ (fusedSeed1 + 0xbb67ae85U);
  auto state = rngStateBuffer.Get<int32_t>();
  auto initial = out.ReinterpretCast<int32_t>();
  CreateVecIndex(initial, static_cast<int32_t>(walk), calc); PipeBarrier<PIPE_V>();
  if (outputMode) {
    Muls(initial, initial, static_cast<int32_t>(len / 4), calc); PipeBarrier<PIPE_V>();
    Adds(initial, initial, static_cast<int32_t>(group), calc); PipeBarrier<PIPE_V>();
  }
  auto tmp = state[4 * kRngLanes], key = state[5 * kRngLanes];
  RngMultiply(state[3 * kRngLanes], state[2 * kRngLanes], initial, 0xd2511f53U, calc);
  Duplicate(key, static_cast<int32_t>(round0Key), calc); PipeBarrier<PIPE_V>();
  RngXor(state[2 * kRngLanes], state[2 * kRngLanes], key, tmp, calc);
  RngMultiply(initial[kRngLanes], initial, state[2 * kRngLanes], 0xcd9e8d57U, calc);
  Duplicate(key, static_cast<int32_t>(round1Key0), calc); PipeBarrier<PIPE_V>();
  RngXor(initial, initial, key, tmp, calc);
  Duplicate(key, static_cast<int32_t>(round1Key1), calc); PipeBarrier<PIPE_V>();
  RngXor(initial[2 * kRngLanes], state[3 * kRngLanes], key, tmp, calc);
  Duplicate(initial[3 * kRngLanes], static_cast<int32_t>(constantA), calc); PipeBarrier<PIPE_V>();
  if constexpr (Prefetch) CopyPairRange(0, count * 2 / 10, receive, selected, records);
  PhiloxRounds2To9<Prefetch>(initial, state, count, calc, receive, selected, records);
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessRandom() {
  fusedSeed0 = static_cast<uint32_t>(rp.GetValue(0));
  fusedSeed1 = static_cast<uint32_t>(rp.GetValue(1));
  fusedOffset0 = static_cast<uint32_t>(rp.GetValue(2));
  fusedOffset1 = static_cast<uint32_t>(rp.GetValue(3));
  if (outputMode == 3) {
    auto metadata = rngStateBuffer.Get<uint32_t>();
    metadata.SetValue(0, fusedSeed0); metadata.SetValue(1, fusedSeed1);
    metadata.SetValue(2, fusedOffset0); metadata.SetValue(3, fusedOffset1); PipeBarrier<PIPE_ALL>();
    GlobalTensor<uint32_t> output;
    output.SetGlobalBuffer((__gm__ uint32_t*)graphFlags.GetPhyAddr(), 4);
    if (GetBlockIdx() == 0) DataCopyPad(output, metadata, DataCopyExtParams{1, 16, 0, 0, 0});
    return;
  }
  if (!outputMode) InitFlatRngIndices();
  auto state = rngStateBuffer.Get<int32_t>();
  Duplicate(state[8 * kRngLanes], 65535, kRngLanes);
  Duplicate(state[9 * kRngLanes], 0x7fffff, kRngLanes);
  GlobalTensor<float> output;
  output.SetGlobalBuffer((__gm__ float*)graphFlags.GetPhyAddr(), static_cast<uint64_t>(s) * len);
  const uint32_t groups = static_cast<uint64_t>(s) * len / 4;
  const uint32_t flatSpan = ((groups + GetBlockNum() - 1) / GetBlockNum() + 15) / 16 * 16;
  const uint32_t begin = outputMode ? first : GetBlockIdx() * flatSpan;
  const uint32_t end = outputMode ? last : (begin + flatSpan < groups ? begin + flatSpan : groups);
  for (uint32_t walk = begin; walk < end; walk += kRngLanes) {
    const uint32_t count = end - walk < kRngLanes ? end - walk : kRngLanes;
    for (uint32_t group = 0; group < (outputMode ? len / 4 : 1); ++group) {
      auto out = rngOutQueue.AllocTensor<float>();
      FillPhiloxTile<false>(out, walk, group, count);
      if (outputMode) {
        rngOutQueue.EnQue(out);
        auto ready = rngOutQueue.DeQue<float>();
        DataCopyExtParams cp{4, count * 4, (kRngLanes - (count + 7) / 8 * 8) / 8, (s - count) * 4, 0};
        DataCopyPad(output[static_cast<uint64_t>(group * 4) * s + walk], ready, cp);
        rngOutQueue.FreeTensor(ready);
      } else {
        PipeBarrier<PIPE_V>();
        auto packed = rngOutQueue.AllocTensor<float>();
        Gather(packed, out, rngIndexBuffer.Get<uint32_t>(), 0, count * 4);
        rngOutQueue.EnQue(packed);
        auto ready = rngOutQueue.DeQue<float>();
        DataCopyPad(output[static_cast<uint64_t>(walk) * 4], ready, DataCopyExtParams{1, count * 16, 0, 0, 0});
        rngOutQueue.FreeTensor(ready);
        rngOutQueue.FreeTensor(out);
      }
    }
  }
}

}  // namespace opsgnn
