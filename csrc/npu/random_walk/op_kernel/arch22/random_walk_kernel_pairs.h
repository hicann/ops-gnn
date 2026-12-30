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
__aicore__ inline void KernelRandomWalk<IndexT>::InitBuildPairsIndices(
    LocalTensor<int32_t>& indices, LocalTensor<int32_t>& metaIndices,
    LocalTensor<int32_t>& output, uint32_t B) {
  CreateVecIndex(indices, int32_t(0), B * 4); PipeBarrier<PIPE_V>();
  ShiftRight(output, indices, int32_t(2), B * 4); PipeBarrier<PIPE_V>();
  Muls(output, output, int32_t(16), B * 4);
  Muls(indices, indices, int32_t(4), B * 4); PipeBarrier<PIPE_V>();
  Add(indices, indices, output, B * 4); PipeBarrier<PIPE_V>();
  CreateVecIndex(metaIndices, int32_t(0), B * 4); PipeBarrier<PIPE_V>();
  ShiftRight(output, metaIndices, int32_t(2), B * 4); PipeBarrier<PIPE_V>();
  Muls(output, output, int32_t(4), B * 4); PipeBarrier<PIPE_V>();
  Sub(metaIndices, metaIndices, output, B * 4); PipeBarrier<PIPE_V>();
  Mins(metaIndices, metaIndices, int32_t(2), B * 4); PipeBarrier<PIPE_V>();
  Muls(metaIndices, metaIndices, int32_t(B), B * 4);
  ShiftRight(output, output, int32_t(2), B * 4); PipeBarrier<PIPE_V>();
  Add(metaIndices, metaIndices, output, B * 4); PipeBarrier<PIPE_V>();
  Muls(metaIndices, metaIndices, int32_t(4), B * 4); PipeBarrier<PIPE_V>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::BuildPairs() {
  constexpr uint32_t B = 1536;
  auto arena = shardBuffer.Get<int32_t>();
  auto firstNode = arena, addresses = arena[B], replies = arena[B * 2], metadata = arena[B * 3];
  auto output = arena[B * 10], indices = arena[B * 14], metaIndices = arena[B * 18];
  auto table = PairTable();
  InitBuildPairsIndices(indices, metaIndices, output, B);
  const uint32_t span = ((uint64_t(e) + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  const uint32_t begin = GetBlockIdx() * span, end = begin + span < e ? begin + span : e;
  for (uint32_t base = begin; base < end; base += B) {
    const uint32_t count = end - base < B ? end - base : B, words = count * 4;
    DataCopyPad(firstNode, ci[base], DataCopyExtParams{1, count * 4, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    Maxs(firstNode, firstNode, int32_t(0), count); PipeBarrier<PIPE_V>();
    Mins(firstNode, firstNode, int32_t(n - 1), count); PipeBarrier<PIPE_V>();
    Muls(addresses, firstNode, int32_t(4), count); PipeBarrier<PIPE_ALL>();
    const __ubuf__ int32_t* __restrict__ selected = (__ubuf__ int32_t*)addresses.GetPhyAddr();
    __ubuf__ int32_t* __restrict__ receive = (__ubuf__ int32_t*)replies.GetPhyAddr();
    __gm__ int32_t* __restrict__ columns = (__gm__ int32_t*)ci.GetPhyAddr();
    if ASCEND_IS_AIV {
      uint32_t i = 0;
      for (; i + 8 <= count; i += 8) {
        #pragma unroll
        for (uint32_t k = 0; k < 8; k++)
          copy_gm_to_ubuf_align_b32(receive + (i + k) * 8, columns + selected[i + k], 0, 1, 16, 0, 0, 0, 0);
      }
      for (; i < count; i++) copy_gm_to_ubuf_align_b32(receive + i * 8, columns + selected[i], 0, 1, 16, 0, 0, 0, 0);
    }
    PipeBarrier<PIPE_ALL>();
    Gather(output, replies, indices.ReinterpretCast<uint32_t>(), 0, words); PipeBarrier<PIPE_V>();
    ShiftRight(addresses, firstNode, int32_t(10), count); PipeBarrier<PIPE_V>();
    Muls(addresses, addresses, int32_t(1024), count); PipeBarrier<PIPE_V>();
    Sub(firstNode, firstNode, addresses, count); PipeBarrier<PIPE_V>();
    Muls(firstNode, firstNode, int32_t(1 << 20), count);
    Muls(addresses, addresses, int32_t(1024), count);
    Duplicate(replies, int32_t(0), B); PipeBarrier<PIPE_V>();
    Gather(metadata, firstNode, metaIndices.ReinterpretCast<uint32_t>(), 0, words); PipeBarrier<PIPE_V>();
    Add(output, output, metadata, words); PipeBarrier<PIPE_ALL>();
    DataCopyPad(table[uint64_t(base) * 4], output, DataCopyExtParams{1, words * 4, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::PairStepPrepareLookup(
    uint32_t base, uint32_t step, uint32_t count, LocalTensor<int32_t>& nodes,
    LocalTensor<int32_t>& edges, LocalTensor<float>& draws, LocalTensor<uint32_t>& indices) {
  DataCopyExtParams copy{1, count * 4, 0, 0, 0};
  Muls(draws, draws, float(4), count); PipeBarrier<PIPE_V>();
  Cast(edges, draws, RoundMode::CAST_FLOOR, count); PipeBarrier<PIPE_V>();
  Mins(edges, edges, int32_t(3), count);
  Muls(nodes, nodes, int32_t(4), count); PipeBarrier<PIPE_V>();
  Add(edges, edges, nodes, count); PipeBarrier<PIPE_ALL>();
  if (writeEdges) { DataCopyPad(edgeGm[uint64_t(step) * edgesPitch + base], edges, copy); PipeBarrier<PIPE_ALL>(); }
  ShiftRight(nodes, edges, int32_t(1), count); PipeBarrier<PIPE_V>();
  Muls(nodes, nodes, int32_t(2), count); PipeBarrier<PIPE_V>();
  Sub(indices.ReinterpretCast<int32_t>(), edges, nodes, count); PipeBarrier<PIPE_V>();
  Muls(indices.ReinterpretCast<int32_t>(), indices.ReinterpretCast<int32_t>(), int32_t(16), count);
  Muls(nodes, nodes, int32_t(4), count);
  CreateVecIndex(draws.ReinterpretCast<int32_t>(), int32_t(0), count); PipeBarrier<PIPE_V>();
  Muls(draws.ReinterpretCast<int32_t>(), draws.ReinterpretCast<int32_t>(), int32_t(32), count); PipeBarrier<PIPE_V>();
  Add(indices.ReinterpretCast<int32_t>(), indices.ReinterpretCast<int32_t>(), draws.ReinterpretCast<int32_t>(), count);
  PipeBarrier<PIPE_ALL>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::PairStepDecodeTwo(
    uint32_t base, uint32_t step, uint32_t count, LocalTensor<int32_t>& nodes,
    LocalTensor<int32_t>& edges, LocalTensor<int32_t>& replies, LocalTensor<float>& draws,
    LocalTensor<uint32_t>& indices) {
  DataCopyExtParams copy{1, count * 4, 0, 0, 0};
  Gather(nodes, replies, indices, 0, count);
  Gather(edges, replies, indices, 4, count); PipeBarrier<PIPE_V>();
  ShiftRight(nodes, nodes, int32_t(20), count);
  ShiftRight(edges, edges, int32_t(20), count); PipeBarrier<PIPE_V>();
  Muls(edges, edges, int32_t(1024), count); PipeBarrier<PIPE_V>();
  Add(nodes, nodes, edges, count); PipeBarrier<PIPE_ALL>();
  DataCopyPad(walkGm[uint64_t(step + 1) * nodesPitch + base], nodes, copy); PipeBarrier<PIPE_ALL>();
  Muls(draws, draws, float(4), count); PipeBarrier<PIPE_V>();
  Cast(edges, draws, RoundMode::CAST_FLOOR, count); PipeBarrier<PIPE_V>();
  Mins(edges, edges, int32_t(3), count); PipeBarrier<PIPE_V>();
  Muls(draws.ReinterpretCast<int32_t>(), edges, int32_t(4), count);
  Muls(nodes, nodes, int32_t(4), count); PipeBarrier<PIPE_V>();
  Add(edges, edges, nodes, count); PipeBarrier<PIPE_ALL>();
  if (writeEdges) { DataCopyPad(edgeGm[uint64_t(step + 1) * edgesPitch + base], edges, copy); PipeBarrier<PIPE_ALL>(); }
  Add(indices.ReinterpretCast<int32_t>(), indices.ReinterpretCast<int32_t>(), draws.ReinterpretCast<int32_t>(), count);
  PipeBarrier<PIPE_V>();
  Gather(nodes, replies, indices, 0, count); PipeBarrier<PIPE_V>();
  ShiftLeft(nodes.ReinterpretCast<uint32_t>(), nodes.ReinterpretCast<uint32_t>(), uint32_t(12), count); PipeBarrier<PIPE_V>();
  ShiftRight(nodes.ReinterpretCast<uint32_t>(), nodes.ReinterpretCast<uint32_t>(), uint32_t(12), count); PipeBarrier<PIPE_ALL>();
  DataCopyPad(walkGm[uint64_t(step + 2) * nodesPitch + base], nodes, copy); PipeBarrier<PIPE_ALL>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessPairsFused() {
  constexpr uint32_t B = kRngLanes;
  auto arena = shardBuffer.Get<int32_t>();
  auto nodes = arena, edges = arena[B * 2], replies = arena[B * 4];
  auto draws = arena[B].ReinterpretCast<float>();
  auto indices = arena[B * 3].ReinterpretCast<uint32_t>();
  auto table = PairTable(); auto rngState = rngStateBuffer.Get<int32_t>();
  Duplicate(rngState[8 * kRngLanes], int32_t(65535), kRngLanes);
  Duplicate(rngState[9 * kRngLanes], int32_t(0x7fffff), kRngLanes); PipeBarrier<PIPE_V>();
  auto currentDraws = rngOutQueue.AllocTensor<float>(), followingDraws = rngOutQueue.AllocTensor<float>();
  for (uint32_t base = first; base < last; base += B) {
    const uint32_t count = last - base < B ? last - base : B;
    DataCopyExtParams copy{1, count * 4, 0, 0, 0};
    DataCopyPad(nodes, starts[base], copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    DataCopyPad(walkGm[base], nodes, copy); PipeBarrier<PIPE_ALL>();
    FillPhiloxTile(currentDraws, base, 0, count); PipeBarrier<PIPE_ALL>();
    for (uint32_t step = 0; step < len; step += 2) {
      Adds(draws, currentDraws[(step & 3) * kRngLanes], float(0), count); PipeBarrier<PIPE_V>();
      PairStepPrepareLookup(base, step, count, nodes, edges, draws, indices);
      const __ubuf__ int32_t* __restrict__ selected = (__ubuf__ int32_t*)nodes.GetPhyAddr();
      __ubuf__ int32_t* __restrict__ receive = (__ubuf__ int32_t*)replies.GetPhyAddr();
      __gm__ int32_t* __restrict__ records = (__gm__ int32_t*)table.GetPhyAddr();
      if ((step & 3) == 0 && step + 4 < len)
        FillPhiloxTile<true>(followingDraws, base, step / 4 + 1, count, receive, selected, records);
      else
        CopyPairRange(0, count, receive, selected, records);
      Adds(draws, currentDraws[((step + 1) & 3) * kRngLanes], float(0), count); PipeBarrier<PIPE_ALL>();
      PairStepDecodeTwo(base, step, count, nodes, edges, replies, draws, indices);
      if ((step & 3) == 2) { auto swap = currentDraws; currentDraws = followingDraws; followingDraws = swap; }
    }
  }
  rngOutQueue.FreeTensor(currentDraws); rngOutQueue.FreeTensor(followingDraws);
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessPairs() {
  constexpr uint32_t B = 3328;
  auto arena = shardBuffer.Get<int32_t>();
  auto nodes = arena, edges = arena[B * 2], replies = arena[B * 4];
  auto draws = arena[B].ReinterpretCast<float>();
  auto indices = arena[B * 3].ReinterpretCast<uint32_t>();
  auto table = PairTable();
  for (uint32_t base = first; base < last; base += B) {
    const uint32_t count = last - base < B ? last - base : B;
    DataCopyExtParams copy{1, count * 4, 0, 0, 0};
    DataCopyPad(nodes, starts[base], copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    DataCopyPad(walkGm[base], nodes, copy); PipeBarrier<PIPE_ALL>();
    for (uint32_t step = 0; step < len; step += 2) {
      DataCopyPad(draws, rnd[uint64_t(step) * s + base], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
      PipeBarrier<PIPE_ALL>();
      PairStepPrepareLookup(base, step, count, nodes, edges, draws, indices);
      CopyPairRange(0, count, (__ubuf__ int32_t*)replies.GetPhyAddr(),
                    (__ubuf__ int32_t*)nodes.GetPhyAddr(), (__gm__ int32_t*)table.GetPhyAddr());
      DataCopyPad(draws, rnd[uint64_t(step + 1) * s + base], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
      PipeBarrier<PIPE_ALL>();
      PairStepDecodeTwo(base, step, count, nodes, edges, replies, draws, indices);
    }
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessUniformColumns() {
  constexpr uint32_t B = 3328;
  auto arena = shardBuffer.Get<int32_t>();
  auto nodes = arena, edges = arena[B * 2], replies = arena[B * 4];
  auto draws = arena[B].ReinterpretCast<float>();
  auto indices = arena[B * 3].ReinterpretCast<uint32_t>();
  CreateVecIndex(indices.ReinterpretCast<int32_t>(), int32_t(0), B); PipeBarrier<PIPE_V>();
  Muls(indices.ReinterpretCast<int32_t>(), indices.ReinterpretCast<int32_t>(), int32_t(32), B); PipeBarrier<PIPE_ALL>();
  for (uint32_t base = first; base < last; base += B) {
    const uint32_t count = last - base < B ? last - base : B;
    DataCopyExtParams copy{1, count * 4, 0, 0, 0};
    DataCopyPad(nodes, starts[base], copy, DataCopyPadExtParams<int32_t>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    DataCopyPad(walkGm[base], nodes, copy); PipeBarrier<PIPE_ALL>();
    for (uint32_t step = 0; step < len; ++step) {
      DataCopyPad(draws, rnd[uint64_t(step) * s + base], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
      PipeBarrier<PIPE_ALL>();
      Muls(draws, draws, float(int32_t(regularDegree)), count); PipeBarrier<PIPE_V>();
      Cast(edges, draws, RoundMode::CAST_FLOOR, count); PipeBarrier<PIPE_V>();
      Mins(edges, edges, int32_t(regularDegree - 1), count); PipeBarrier<PIPE_V>();
      Muls(nodes, nodes, int32_t(regularDegree), count); PipeBarrier<PIPE_V>();
      Add(edges, edges, nodes, count); PipeBarrier<PIPE_ALL>();
      if (writeEdges) { DataCopyPad(edgeGm[uint64_t(step) * edgesPitch + base], edges, copy); PipeBarrier<PIPE_ALL>(); }
      ShiftRight(nodes, edges, int32_t(3), count); PipeBarrier<PIPE_V>();
      Muls(nodes, nodes, int32_t(8), count); PipeBarrier<PIPE_V>();
      Sub(indices.ReinterpretCast<int32_t>(), edges, nodes, count); PipeBarrier<PIPE_V>();
      Muls(indices.ReinterpretCast<int32_t>(), indices.ReinterpretCast<int32_t>(), int32_t(4), count);
      CreateVecIndex(draws.ReinterpretCast<int32_t>(), int32_t(0), count); PipeBarrier<PIPE_V>();
      Muls(draws.ReinterpretCast<int32_t>(), draws.ReinterpretCast<int32_t>(), int32_t(32), count); PipeBarrier<PIPE_V>();
      Add(indices.ReinterpretCast<int32_t>(), indices.ReinterpretCast<int32_t>(), draws.ReinterpretCast<int32_t>(), count);
      PipeBarrier<PIPE_ALL>();
      CopyPairRange(0, count, (__ubuf__ int32_t*)replies.GetPhyAddr(),
                    (__ubuf__ int32_t*)nodes.GetPhyAddr(), (__gm__ int32_t*)ci.GetPhyAddr());
      PipeBarrier<PIPE_ALL>();
      Gather(nodes, replies, indices, 0, count); PipeBarrier<PIPE_ALL>();
      DataCopyPad(walkGm[uint64_t(step + 1) * nodesPitch + base], nodes, copy); PipeBarrier<PIPE_ALL>();
    }
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessBandwidthProbe() {
  auto tile = streamBuffer.Get<IndexT>();
  for (uint32_t repeat = 0; repeat < len; ++repeat) {
    for (uint32_t offset = 0; offset < e; offset += 16384) {
      const uint32_t count = e - offset < 16384 ? e - offset : 16384;
      DataCopyPad(tile, ci[offset], DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(IndexT)), 0, 0, 0},
                  DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
      PipeBarrier<PIPE_ALL>();
    }
  }
  graphFlags.SetValue(GetBlockIdx() * 16, static_cast<int32_t>(tile.GetValue(0)));
  DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(graphFlags);
}

template <typename IndexT>
__aicore__ inline bool KernelRandomWalk<IndexT>::CheckRegularDense(
    uint64_t begin, uint64_t end, uint32_t degree) {
  auto rows = checkBuffer.Get<IndexT>();
  // Accumulate the per-tile maximum |rowptr - tile*degree| in a vector and
  // read it once after the loop: a scalar readback per 512-row tile stalls
  // the pipeline on PIPE_ALL for every tile.
  auto values = boundsFloatBuffer.Get<float>(), expected = boundsWorkBuffer.Get<float>();
  auto result = boundsResultBuffer.Get<float>();
  auto accMax = values[512], tmpBuf = values[768];
  Duplicate(accMax, float(0), 512); PipeBarrier<PIPE_V>();
  for (uint64_t tile = begin; tile < end; tile += 512) {
    const uint32_t count = end - tile < 512 ? end - tile : 512;
    DataCopyPad(rows, rp[tile], DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(IndexT)), 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    Cast(values, rows, RoundMode::CAST_NONE, count);
    CreateVecIndex(expected, static_cast<float>(static_cast<int32_t>(tile)), count); PipeBarrier<PIPE_V>();
    Muls(expected, expected, static_cast<float>(static_cast<int32_t>(degree)), count); PipeBarrier<PIPE_V>();
    Sub(values, values, expected, count); PipeBarrier<PIPE_V>();
    Abs(values, values, count); PipeBarrier<PIPE_V>();
    Max(accMax, accMax, values, count); PipeBarrier<PIPE_V>();
  }
  ReduceMax(result, accMax, tmpBuf, 512, false); PipeBarrier<PIPE_ALL>();
  return result.GetValue(0) == 0.0f;
}

template <typename IndexT>
__aicore__ inline bool KernelRandomWalk<IndexT>::CheckRegularScalar(
    uint64_t begin, uint64_t end, uint32_t degree) {
  auto rows = checkBuffer.Get<IndexT>();
  bool valid = true;
  for (uint64_t tile = begin; tile < end && valid; tile += 512) {
    const uint32_t count = end - tile < 512 ? end - tile : 512;
    DataCopyPad(rows, rp[tile], DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(IndexT)), 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < count; ++i)
      if (rows.GetValue(i) != static_cast<int64_t>(tile + i) * degree) { valid = false; break; }
  }
  return valid;
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessCheckRegular() {
  const uint64_t begin = (static_cast<uint64_t>(n) + 1) * GetBlockIdx() / checkBlocks;
  const uint64_t end = (static_cast<uint64_t>(n) + 1) * (GetBlockIdx() + 1) / checkBlocks;
  const uint32_t degree = n ? e / n : 0;
  bool valid = false;
  if constexpr (sizeof(IndexT) == 4) {
    valid = e < 16777216 ? CheckRegularDense(begin, end, degree)
                         : CheckRegularScalar(begin, end, degree);
  } else {
    valid = CheckRegularScalar(begin, end, degree);
  }
  bool boundsValid = false;
  if constexpr (sizeof(IndexT) == 4) {
    if (valid && uniform && n <= 16777216) boundsValid = CheckIndexBounds(ci, e) && CheckIndexBounds(starts, s);
  }
  graphFlags.SetValue(GetBlockIdx() * 16, valid ? 1 : 0);
  graphFlags.SetValue(GetBlockIdx() * 16 + 1, boundsValid ? 1 : 0);
  DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(graphFlags);
}

template <typename IndexT>
__aicore__ inline bool KernelRandomWalk<IndexT>::CheckIndexBounds(GlobalTensor<IndexT>& source, uint32_t size) {
  auto indices = checkBuffer.Get<IndexT>();
  auto values = boundsFloatBuffer.Get<float>(), work = boundsWorkBuffer.Get<float>();
  auto tmp = values[512];
  auto result = boundsResultBuffer.Get<float>();
  const uint64_t begin = static_cast<uint64_t>(size) * GetBlockIdx() / checkBlocks;
  const uint64_t end = static_cast<uint64_t>(size) * (GetBlockIdx() + 1) / checkBlocks;
  // Accumulate the per-core min/max in vectors and read the reduction once:
  // a scalar readback per 512-element tile serialises the pipeline on PIPE_ALL.
  Duplicate(work, float(2147483647.0f), 512);
  Duplicate(values, float(-2147483648.0f), 512);
  PipeBarrier<PIPE_V>();
  for (uint64_t off = begin; off < end; off += 512) {
    const uint32_t count = end - off < 512 ? end - off : 512;
    DataCopyPad(indices, source[off], DataCopyExtParams{1, count * 4, 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    Cast(result, indices, RoundMode::CAST_NONE, count); PipeBarrier<PIPE_V>();
    Min(work, work, result, count); PipeBarrier<PIPE_V>();
    Max(values, values, result, count); PipeBarrier<PIPE_V>();
  }
  ReduceMin(result, work, tmp, 512, false); PipeBarrier<PIPE_ALL>();
  const float minimum = result.GetValue(0);
  ReduceMax(result, values, tmp, 512, false); PipeBarrier<PIPE_ALL>();
  const float maximum = result.GetValue(0);
  return minimum >= 0 && maximum < static_cast<float>(static_cast<int32_t>(n));
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::LoadGraphFlagsAndSeed() {
  if (phase == 2) {
    degreeOne = true; trustedGraph = true;
    for (uint32_t i = 0; i < checkBlocks; ++i) {
      if (graphFlags.GetValue(i * 16) != 1) degreeOne = false;
      if (graphFlags.GetValue(i * 16 + 1) != 1) trustedGraph = false;
    }
    if (degreeOne) regularDegree = n ? e / n : 0;
    degreeOne = regularDegree == 1;
  }
  if (outputMode == 3) {
    GlobalTensor<uint32_t> seed;
    seed.SetGlobalBuffer((__gm__ uint32_t*)rnd.GetPhyAddr(), 4);
    fusedSeed0 = seed.GetValue(0); fusedSeed1 = seed.GetValue(1);
    fusedOffset0 = seed.GetValue(2); fusedOffset1 = seed.GetValue(3);
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessOutputMode() {
  if constexpr (sizeof(IndexT) == 4) {
    if (trustedGraph && (regularDegree == 4 || regularDegree == 8) && walkSpan <= 8192) {
      if (UsePairs()) { if (outputMode == 3) ProcessPairsFused(); else ProcessPairs(); }
      else ProcessUniformColumns();
      return;
    }
  }
  ProcessWalks<true, false>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::Process() {
  if (phase == 5) { if constexpr (sizeof(IndexT) == 4) { if (UsePairs()) BuildPairs(); } return; }
  if (phase == 4) { if constexpr (sizeof(IndexT) == 4) ProcessRandom(); return; }
  if (phase == 3) { ProcessBandwidthProbe(); return; }
  if (phase == 0) { ProcessCheckRegular(); return; }
  LoadGraphFlagsAndSeed();
  if (outputMode) { ProcessOutputMode(); return; }
  if (localGraph) {
    localRows = rowBuffer.Get<IndexT>(); localCols = colBuffer.Get<IndexT>();
    DataCopyPad(localRows, rp, DataCopyExtParams{1, static_cast<uint32_t>((n + 1) * sizeof(IndexT)), 0, 0, 0},
                DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
    if (e) DataCopyPad(localCols, ci, DataCopyExtParams{1, static_cast<uint32_t>(e * sizeof(IndexT)), 0, 0, 0},
                       DataCopyPadExtParams<IndexT>{false, 0, 0, 0});
    PipeBarrier<PIPE_ALL>();
    DispatchWalks<true>();
  } else {
    DispatchWalks<false>();
  }
}

}  // namespace opsgnn
