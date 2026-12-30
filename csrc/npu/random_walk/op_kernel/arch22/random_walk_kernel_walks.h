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
template <bool Uniform, bool Local, bool DegreeOne>
__aicore__ inline int64_t KernelRandomWalk<IndexT>::PickWalkEdge(
    uint32_t walk, uint32_t step, int64_t current, int64_t previous) {
  if (current < 0 || current >= n) return -1;
  if (DegreeOne) return current;
  const int64_t begin = Rowptr<Local>(current), end = Rowptr<Local>(current + 1);
  const int64_t degree = end - begin;
  if (degree <= 0) return -1;
  if (degree == 1) return begin;
  float u = RandomAt(walk, step);
  if (u < 0.0f) u = 0.0f;
  if (u >= 1.0f) u = 0.99999994f;
  if (Uniform || previous < 0) {
    int64_t offset = static_cast<int64_t>(u * degree);
    return begin + (offset >= degree ? degree - 1 : offset);
  }
  float total = 0.0f;
  for (int64_t i = begin; i < end; ++i) total += Weight<Local>(previous, Column<Local>(i));
  const float target = u * total;
  float cumulative = 0.0f;
  for (int64_t i = begin; i < end; ++i) {
    cumulative += Weight<Local>(previous, Column<Local>(i));
    if (target < cumulative) return i;
  }
  return end - 1;
}

template <typename IndexT>
template <bool Uniform, bool Local, bool DegreeOne>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessWalks() {
  for (uint32_t walk = first; walk < last; ++walk) {
    int64_t current = starts.GetValue(walk), previous = -1;
    const uint64_t nodeBase = outputMode ? walk : static_cast<uint64_t>(walk) * nodesPitch;
    const uint64_t edgeBase = outputMode ? walk : static_cast<uint64_t>(walk) * edgesPitch;
    walkGm.SetValue(nodeBase, current);
    for (uint32_t step = 0; step < len; ++step) {
      const int64_t edge = PickWalkEdge<Uniform, Local, DegreeOne>(walk, step, current, previous);
      const int64_t next = edge < 0 ? current : Column<Local>(edge);
      if (writeEdges) edgeGm.SetValue(edgeBase + (outputMode ? static_cast<uint64_t>(step) * edgesPitch : step), edge);
      walkGm.SetValue(nodeBase + (outputMode ? static_cast<uint64_t>(step + 1) * nodesPitch : step + 1), next);
      if (!Uniform) previous = current;
      current = next;
    }
  }
  DataCacheCleanAndInvalid<IndexT, CacheLine::ENTIRE_DATA_CACHE>(walkGm);
}

template <typename IndexT>
template <bool Local>
__aicore__ inline int64_t KernelRandomWalk<IndexT>::PickUniformBatchEdge(int64_t u, float draw) {
  if (u < 0 || u >= n) return -1;
  if (regularDegree) {
    int64_t offset = static_cast<int64_t>(draw * regularDegree);
    return u * regularDegree + (offset >= regularDegree ? regularDegree - 1 : offset);
  }
  if (degreeOne) return u;
  const int64_t begin = Rowptr<Local>(u), end = Rowptr<Local>(u + 1);
  if (end <= begin) return -1;
  draw = draw < 0 ? 0 : (draw >= 1 ? 0.99999994f : draw);
  int64_t offset = static_cast<int64_t>(draw * (end - begin));
  return begin + (offset >= end - begin ? end - begin - 1 : offset);
}

template <typename IndexT>
template <bool Local>
__aicore__ inline void KernelRandomWalk<IndexT>::RunUniformBatchTile(
    uint32_t base, uint32_t batch, uint32_t tile, uint32_t steps, int64_t* current, int64_t* selected) {
  auto randomTile = randomBuffer.Get<float>();
  auto nodeTile = nodeBuffer.Get<IndexT>(), edgeTile = edgeBuffer.Get<IndexT>();
  for (uint32_t b = 0; b < batch; ++b) {
    DataCopyPad(randomTile[b * kStepTile], rnd[static_cast<uint64_t>(base + b) * len + tile],
                DataCopyExtParams{1, static_cast<uint32_t>(steps * sizeof(float)), 0, 0, 0},
                DataCopyPadExtParams<float>{false, 0, 0, 0});
    if (tile == 0) nodeTile.SetValue(b * kNodeTile, current[b]);
  }
  PipeBarrier<PIPE_ALL>();
  for (uint32_t step = 0; step < steps; ++step) {
    for (uint32_t b = 0; b < batch; ++b) {
      const int64_t edge = PickUniformBatchEdge<Local>(current[b], randomTile.GetValue(b * kStepTile + step));
      selected[b] = edge;
      edgeTile.SetValue(b * kStepTile + step, edge);
      if constexpr (!Local) {
        if (edge >= 0) DataCachePreload(ciCache[(edge * sizeof(IndexT) / 64) * 8], static_cast<int16_t>(0));
      }
    }
    for (uint32_t b = 0; b < batch; ++b) {
      const int64_t next = selected[b] >= 0 ? Column<Local>(selected[b]) : current[b];
      nodeTile.SetValue(b * kNodeTile + step + (tile == 0 ? 1 : 0), next);
      current[b] = next;
    }
  }
  PipeBarrier<PIPE_ALL>();
  for (uint32_t b = 0; b < batch; ++b) {
    const uint32_t nodeCount = steps + (tile == 0 ? 1 : 0);
    DataCopyPad(walkGm[static_cast<uint64_t>(base + b) * nodesPitch + tile + (tile == 0 ? 0 : 1)],
                nodeTile[b * kNodeTile], DataCopyExtParams{1, static_cast<uint32_t>(nodeCount * sizeof(IndexT)), 0, 0, 0});
    if (writeEdges) {
      DataCopyPad(edgeGm[static_cast<uint64_t>(base + b) * edgesPitch + tile],
                  edgeTile[b * kStepTile], DataCopyExtParams{1, static_cast<uint32_t>(steps * sizeof(IndexT)), 0, 0, 0});
    }
  }
  PipeBarrier<PIPE_ALL>();
}

template <typename IndexT>
template <bool Local>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessUniformBatch() {
  for (uint32_t base = first; base < last; base += kWalkBatch) {
    const uint32_t batch = last - base < kWalkBatch ? last - base : kWalkBatch;
    int64_t current[kWalkBatch], selected[kWalkBatch];
    for (uint32_t b = 0; b < batch; ++b) current[b] = starts.GetValue(base + b);
    for (uint32_t tile = 0; tile < len; tile += kStepTile) {
      const uint32_t steps = len - tile < kStepTile ? len - tile : kStepTile;
      RunUniformBatchTile<Local>(base, batch, tile, steps, current, selected);
    }
  }
}

template <typename IndexT>
template <bool Local, int32_t ConstantDegree>
__aicore__ inline void KernelRandomWalk<IndexT>::RawStepTrusted(
    uint32_t batch, uint32_t steps, uint32_t tile, int32_t degree, int32_t* current, int32_t* chosen,
    __ubuf__ int32_t* offsetPtr, __ubuf__ int32_t* nodePtr, __ubuf__ int32_t* edgePtr,
    const __gm__ IndexT* columnPtr, __ubuf__ IndexT* localColumnPtr) {
  (void)ConstantDegree;
  #pragma unroll
  for (uint32_t b = 0; b < kWalkBatch; ++b) {
    if (b >= batch) continue;
    chosen[b] = current[b] * degree + offsetPtr[b * kStepTile];
    if constexpr (!Local) DataCachePreload(ciCache, static_cast<int64_t>(chosen[b]) * 4);
  }
  for (uint32_t step = 0; step < steps; ++step) {
    #pragma unroll
    for (uint32_t b = 0; b < kWalkBatch; ++b) {
      if (b >= batch) continue;
      const int32_t edge = chosen[b];
      const int32_t next = Local ? localColumnPtr[edge] : columnPtr[edge];
      edgePtr[b * kStepTile + step] = edge;
      nodePtr[b * kNodeTile + step + (tile == 0 ? 1 : 0)] = next;
      if (step + 1 < steps) {
        chosen[b] = next * degree + offsetPtr[b * kStepTile + step + 1];
        if constexpr (!Local) DataCachePreload(ciCache, static_cast<int64_t>(chosen[b]) * 4);
      }
    }
  }
  #pragma unroll
  for (uint32_t b = 0; b < kWalkBatch; ++b) {
    if (b < batch) current[b] = nodePtr[b * kNodeTile + steps - 1 + (tile == 0 ? 1 : 0)];
  }
}

template <typename IndexT>
template <bool Local>
__aicore__ inline void KernelRandomWalk<IndexT>::RawStepChecked(
    uint32_t batch, uint32_t steps, uint32_t tile, int32_t* current, int32_t* chosen,
    __ubuf__ int32_t* offsetPtr, __ubuf__ int32_t* nodePtr, __ubuf__ int32_t* edgePtr,
    const __gm__ IndexT* columnPtr, __ubuf__ IndexT* localColumnPtr) {
  for (uint32_t step = 0; step < steps; ++step) {
    #pragma unroll
    for (uint32_t b = 0; b < kWalkBatch; ++b) {
      if (b >= batch) continue;
      const int32_t u = current[b];
      const int32_t edge = static_cast<uint32_t>(u) < n
          ? u * static_cast<int32_t>(regularDegree) + offsetPtr[b * kStepTile + step] : -1;
      chosen[b] = edge;
      if constexpr (!Local) { if (edge >= 0) DataCachePreload(ciCache, static_cast<int64_t>(edge) * 4); }
    }
    #pragma unroll
    for (uint32_t b = 0; b < kWalkBatch; ++b) {
      if (b >= batch) continue;
      const int32_t edge = chosen[b];
      int32_t next = current[b];
      if (edge >= 0) next = Local ? localColumnPtr[edge] : columnPtr[edge];
      edgePtr[b * kStepTile + step] = edge;
      nodePtr[b * kNodeTile + step + (tile == 0 ? 1 : 0)] = next;
      current[b] = next;
    }
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::LoadUniformDrawTile(
    uint32_t base, uint32_t tile, uint32_t batch, uint32_t steps,
    const int32_t* current, __ubuf__ int32_t* nodePtr, LocalTensor<float>& randomTile) {
  for (uint32_t b = 0; b < batch; ++b) {
    DataCopyPad(randomTile[b * kStepTile], rnd[static_cast<uint64_t>(base + b) * len + tile],
                DataCopyExtParams{1, steps * 4, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
    if (tile == 0) nodePtr[b * kNodeTile] = current[b];
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::StoreUniformTile(
    uint32_t base, uint32_t tile, uint32_t batch, uint32_t steps,
    LocalTensor<int32_t>& nodes, LocalTensor<int32_t>& edges) {
  for (uint32_t b = 0; b < batch; ++b) {
    DataCopyPad(walkGm[static_cast<uint64_t>(base + b) * nodesPitch + tile + (tile == 0 ? 0 : 1)],
                nodes[b * kNodeTile], DataCopyExtParams{1, (steps + (tile == 0 ? 1U : 0U)) * 4, 0, 0, 0});
    if (writeEdges) {
      DataCopyPad(edgeGm[static_cast<uint64_t>(base + b) * edgesPitch + tile],
                  edges[b * kStepTile], DataCopyExtParams{1, steps * 4, 0, 0, 0});
    }
  }
}

template <typename IndexT>
template <bool Local, bool Trusted, int32_t ConstantDegree, bool FullBatch>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessUniformRaw() {
  auto randomTile = randomBuffer.Get<float>();
  auto offsets = offsetBuffer.Get<int32_t>(), nodes = nodeBuffer.Get<int32_t>(), edges = edgeBuffer.Get<int32_t>();
  auto* offsetPtr = (__ubuf__ int32_t*)offsets.GetPhyAddr();
  auto* nodePtr = (__ubuf__ int32_t*)nodes.GetPhyAddr();
  auto* edgePtr = (__ubuf__ int32_t*)edges.GetPhyAddr();
  const __gm__ IndexT* columnPtr = ci.GetPhyAddr();
  __ubuf__ IndexT* localColumnPtr = nullptr;
  if constexpr (Local) localColumnPtr = (__ubuf__ IndexT*)localCols.GetPhyAddr();
  const int32_t degree = ConstantDegree ? ConstantDegree : static_cast<int32_t>(regularDegree);
  for (uint32_t base = first; base < last; base += kWalkBatch) {
    const uint32_t batch = FullBatch ? kWalkBatch : (last - base < kWalkBatch ? last - base : kWalkBatch);
    int32_t current[kWalkBatch], chosen[kWalkBatch];
    for (uint32_t b = 0; b < batch; ++b) current[b] = starts.GetValue(base + b);
    for (uint32_t tile = 0; tile < len; tile += kStepTile) {
      const uint32_t steps = len - tile < kStepTile ? len - tile : kStepTile;
      LoadUniformDrawTile(base, tile, batch, steps, current, nodePtr, randomTile);
      PipeBarrier<PIPE_ALL>();
      Muls(randomTile, randomTile, static_cast<float>(degree), kWalkBatch * kStepTile); PipeBarrier<PIPE_V>();
      Cast(offsets, randomTile, RoundMode::CAST_FLOOR, kWalkBatch * kStepTile); PipeBarrier<PIPE_V>();
      Mins(offsets, offsets, degree - 1, kWalkBatch * kStepTile); PipeBarrier<PIPE_ALL>();
      if constexpr (Trusted) {
        RawStepTrusted<Local, ConstantDegree>(batch, steps, tile, degree, current, chosen,
                                              offsetPtr, nodePtr, edgePtr, columnPtr, localColumnPtr);
      } else {
        RawStepChecked<Local>(batch, steps, tile, current, chosen,
                              offsetPtr, nodePtr, edgePtr, columnPtr, localColumnPtr);
      }
      PipeBarrier<PIPE_ALL>();
      StoreUniformTile(base, tile, batch, steps, nodes, edges);
      PipeBarrier<PIPE_ALL>();
    }
  }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::InitHybridIndices() {
  auto indices = hybridIndicesBuffer.Get<uint32_t>();
  auto initialIndices = indices[kHybridBatch * kHybridSteps];
  auto current = hybridStateBuffer.Get<int32_t>();
  auto rngIndices = current[kHybridBatch * 2].ReinterpretCast<uint32_t>();
  auto columnIndices = current[kHybridBatch * 3].ReinterpretCast<uint32_t>();
  auto* indexPtr = (__ubuf__ uint32_t*)indices.GetPhyAddr();
  auto* initialPtr = (__ubuf__ uint32_t*)initialIndices.GetPhyAddr();
  for (uint32_t b = 0; b < kHybridBatch; ++b) {
    for (uint32_t t = 0; t < kHybridSteps; ++t) indexPtr[b * kHybridSteps + t] = (t * kHybridBatch + b) * 4;
    for (uint32_t t = 0; t < kHybridNodePitch; ++t)
      initialPtr[b * kHybridNodePitch + t] = ((t < kHybridSteps + 1 ? t : 0) * kHybridBatch + b) * 4;
  }
  CreateVecIndex(rngIndices.ReinterpretCast<int32_t>(), int32_t(0), kHybridBatch);
  CreateVecIndex(columnIndices.ReinterpretCast<int32_t>(), int32_t(0), kHybridBatch); PipeBarrier<PIPE_V>();
  Muls(rngIndices.ReinterpretCast<int32_t>(), rngIndices.ReinterpretCast<int32_t>(), int32_t(kHybridSteps * 4), kHybridBatch);
  Muls(columnIndices.ReinterpretCast<int32_t>(), columnIndices.ReinterpretCast<int32_t>(), int32_t(32), kHybridBatch);
  PipeBarrier<PIPE_ALL>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::HybridStepGather(
    uint32_t batch, LocalTensor<int32_t>& selected, LocalTensor<int32_t>& output,
    LocalTensor<int32_t>& next, LocalTensor<uint32_t>& columnIndices) {
  const __ubuf__ int32_t* __restrict__ selectedPtr = (__ubuf__ int32_t*)selected.GetPhyAddr();
  __ubuf__ int32_t* __restrict__ copyDest = (__ubuf__ int32_t*)output.GetPhyAddr();
  __gm__ IndexT* __restrict__ copySource = (__gm__ IndexT*)ci.GetPhyAddr();
  if ASCEND_IS_AIV {
    uint32_t b = 0;
    for (; b + 8 <= batch; b += 8) {
      #pragma unroll
      for (uint32_t k = 0; k < 8; ++k)
        copy_gm_to_ubuf_align_b32(copyDest + (b + k) * 8, copySource + selectedPtr[b + k], 0, 1, 4, 0, 0, 0, 0);
    }
    for (; b < batch; ++b)
      copy_gm_to_ubuf_align_b32(copyDest + b * 8, copySource + selectedPtr[b], 0, 1, 4, 0, 0, 0, 0);
  }
  PipeBarrier<PIPE_ALL>();
  Gather(next, output, columnIndices, 0, batch); PipeBarrier<PIPE_V>();
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::HybridWriteTile(
    uint32_t base, uint32_t tile, uint32_t batch, uint32_t steps, uint32_t initial,
    LocalTensor<int32_t>& nodes, LocalTensor<int32_t>& edges, LocalTensor<int32_t>& output,
    LocalTensor<uint32_t>& indices, LocalTensor<uint32_t>& initialIndices) {
  const uint32_t nodeCount = steps + initial;
  auto nodeIndices = initial ? initialIndices : indices;
  const uint32_t localPitch = initial ? kHybridNodePitch : kHybridSteps;
  Gather(output, nodes, nodeIndices, 0, batch * localPitch); PipeBarrier<PIPE_ALL>();
  DataCopyExtParams nodeCopy{static_cast<uint16_t>(batch), nodeCount * 4,
      (localPitch - (nodeCount + 7) / 8 * 8) / 8, (nodesPitch - nodeCount) * 4, 0};
  DataCopyPad(walkGm[static_cast<uint64_t>(base) * nodesPitch + tile + (initial ? 0 : 1)], output, nodeCopy);
  PipeBarrier<PIPE_ALL>();
  Gather(output, edges, indices, 0, batch * kHybridSteps); PipeBarrier<PIPE_ALL>();
  DataCopyExtParams edgeCopy{static_cast<uint16_t>(batch), steps * 4,
      (kHybridSteps - (steps + 7) / 8 * 8) / 8, (edgesPitch - steps) * 4, 0};
  if (writeEdges) { DataCopyPad(edgeGm[static_cast<uint64_t>(base) * edgesPitch + tile], output, edgeCopy); PipeBarrier<PIPE_ALL>(); }
}

template <typename IndexT>
__aicore__ inline void KernelRandomWalk<IndexT>::ProcessUniformHybrid() {
  InitHybridIndices();
  auto draws = hybridRandomBuffer.Get<float>();
  auto offsets = hybridOffsetBuffer.Get<int32_t>(), nodes = hybridNodesBuffer.Get<int32_t>();
  auto edges = hybridEdgesBuffer.Get<int32_t>(), output = hybridOutputBuffer.Get<int32_t>();
  auto indices = hybridIndicesBuffer.Get<uint32_t>(), initialIndices = indices[kHybridBatch * kHybridSteps];
  auto current = hybridStateBuffer.Get<int32_t>(), drawOffsets = current[kHybridBatch];
  auto rngIndices = current[kHybridBatch * 2].ReinterpretCast<uint32_t>();
  auto columnIndices = current[kHybridBatch * 3].ReinterpretCast<uint32_t>();
  for (uint32_t base = first; base < last; base += kHybridBatch) {
    const uint32_t batch = last - base < kHybridBatch ? last - base : kHybridBatch;
    DataCopyPad(current, starts[base], DataCopyExtParams{1, batch * 4, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
    for (uint32_t tile = 0; tile < len; tile += kHybridSteps) {
      const uint32_t steps = len - tile < kHybridSteps ? len - tile : kHybridSteps;
      DataCopyExtParams randomCopy{static_cast<uint16_t>(batch), steps * 4, (len - steps) * 4,
          (kHybridSteps - (steps + 7) / 8 * 8) / 8, 0};
      DataCopyPad(draws, rnd[static_cast<uint64_t>(base) * len + tile], randomCopy,
                  DataCopyPadExtParams<float>{false, 0, 0, 0}); PipeBarrier<PIPE_ALL>();
      Muls(draws, draws, static_cast<float>(static_cast<int32_t>(regularDegree)), kHybridBatch * kHybridSteps); PipeBarrier<PIPE_V>();
      Cast(offsets, draws, RoundMode::CAST_FLOOR, kHybridBatch * kHybridSteps); PipeBarrier<PIPE_V>();
      Mins(offsets, offsets, static_cast<int32_t>(regularDegree - 1), kHybridBatch * kHybridSteps); PipeBarrier<PIPE_V>();
      const uint32_t initial = tile == 0 ? 1 : 0;
      if (initial) { Adds(nodes, current, int32_t(0), batch); PipeBarrier<PIPE_V>(); }
      for (uint32_t step = 0; step < steps; ++step) {
        auto state = step ? nodes[(step - 1 + initial) * kHybridBatch] : current;
        auto next = nodes[(step + initial) * kHybridBatch], selected = edges[step * kHybridBatch];
        Gather(drawOffsets, offsets, rngIndices, step * 4, batch);
        Muls(selected, state, static_cast<int32_t>(regularDegree), batch); PipeBarrier<PIPE_V>();
        Add(selected, selected, drawOffsets, batch); PipeBarrier<PIPE_ALL>();
        HybridStepGather(batch, selected, output, next, columnIndices);
      }
      Adds(current, nodes[(steps - 1 + initial) * kHybridBatch], int32_t(0), batch); PipeBarrier<PIPE_V>();
      HybridWriteTile(base, tile, batch, steps, initial, nodes, edges, output, indices, initialIndices);
    }
  }
}

template <typename IndexT>
template <bool Local>
__aicore__ inline void KernelRandomWalk<IndexT>::DispatchWalks() {
  if (!uniform) {
    if (degreeOne) ProcessWalks<true, Local, true>();
    else ProcessWalks<false, Local>();
    return;
  }
  if constexpr (sizeof(IndexT) == 4) {
    if (regularDegree) {
      if constexpr (!Local) { if (trustedGraph) { ProcessUniformHybrid(); return; } }
      if (trustedGraph && regularDegree == 8) {
        const uint32_t savedFirst = first, savedLast = last;
        const uint32_t split = first + (last - first) / kWalkBatch * kWalkBatch;
        last = split; ProcessUniformRaw<Local, true, 8, true>();
        first = split; last = savedLast; ProcessUniformRaw<Local, true, 8, false>();
        first = savedFirst;
      } else if (trustedGraph) {
        ProcessUniformRaw<Local, true>();
      } else {
        ProcessUniformRaw<Local, false>();
      }
      return;
    }
  }
  ProcessUniformBatch<Local>();
}

}  // namespace opsgnn
