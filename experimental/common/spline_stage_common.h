/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Stage primitives shared by the two basis kernels.
//
// ``spline_basis`` and ``spline_basis_backward`` tile the edge axis the same
// way: the same tiling scalars, the same knot vector and wrapped flag, the same
// per-core row range, the same float pseudo tile and the same vector walk.
// Those pieces were byte-identical in the two kernel headers, so they live here
// once and each kernel keeps only the maths that differs. Every helper
// serialises exactly what it replaced, in the same order, so the published
// instruction sequence is unchanged.
#ifndef OPSGNN_EXPERIMENTAL_SPLINE_STAGE_COMMON_H
#define OPSGNN_EXPERIMENTAL_SPLINE_STAGE_COMMON_H

#include "kernel_operator.h"

#include <type_traits>

#include "common/spline_kernel_common.h"
#include "common/spline_ascendc.h"

namespace {

// A zero-valued tiling dimension would make the mixed-radix decode divide by
// zero, so the unusable plan never reaches buffer or cursor arithmetic.
__aicore__ inline bool SplineStageReady(uint32_t edges, uint32_t dims, uint32_t support,
                                        uint32_t degree, uint32_t max_dims,
                                        uint32_t max_degree) {
  return edges != 0u && dims != 0u && support != 0u && degree != 0u && dims <= max_dims &&
         degree <= max_degree;
}

// Binds the knot rows of this launch, one row each, and returns the tile
// height clamped to at least one row: the per-tile buffers size themselves
// from it, and a zero would stall both passes.
__aicore__ inline uint32_t SplinePrepareStage(GlobalTensor<int64_t>& knots_gm,
                                              GlobalTensor<uint8_t>& opened_gm,
                                              GM_ADDR kernel_size, GM_ADDR opened, uint32_t dims,
                                              uint32_t tile_rows) {
  knots_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(kernel_size), dims);
  opened_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(opened), dims);
  return tile_rows < 1u ? 1u : tile_rows;
}

__aicore__ inline void SplineLoadStageParams(LocalTensor<int64_t> knots_local,
                                             LocalTensor<uint8_t> opened_local,
                                             const GlobalTensor<int64_t>& knots_gm,
                                             const GlobalTensor<uint8_t>& opened_gm,
                                             uint32_t dims) {
  const DataCopyExtParams knot_params{1u, static_cast<uint32_t>(dims * 8u), 0u, 0u, 0u};
  const DataCopyPadExtParams<int64_t> knot_pad{
      false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<int64_t>(0)};
  DataCopyPad(knots_local, knots_gm, knot_params, knot_pad);
  const DataCopyExtParams opened_params{1u, static_cast<uint32_t>(dims), 0u, 0u, 0u};
  const DataCopyPadExtParams<uint8_t> opened_pad{
      false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<uint8_t>(0)};
  DataCopyPad(opened_local, opened_gm, opened_params, opened_pad);
  SyncMte2ToScalar();
}

// The float pseudo tile both stages read. Low precision lands in its own row
// buffer and is widened once; the FP32 role is copied straight in.
template <typename T>
__aicore__ inline void SplineLoadPseudoTile(LocalTensor<float> pseudo_local,
                                            TBuf<TPosition::VECCALC>& pseudo_in_buf,
                                            GM_ADDR pseudo_addr, uint64_t row0, uint32_t dims,
                                            uint32_t rows) {
  const uint32_t count = rows * dims;
  GlobalTensor<T> pseudo_tile;
  pseudo_tile.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pseudo_addr) + row0 * dims,
                              static_cast<uint64_t>(count));
  if constexpr (std::is_same<T, float>::value) {
    const DataCopyExtParams in_params{1u, static_cast<uint32_t>(count * 4u), 0u, 0u, 0u};
    const DataCopyPadExtParams<float> pad{false, static_cast<uint8_t>(0),
                                          static_cast<uint8_t>(0), 0.0f};
    DataCopyPad(pseudo_local, pseudo_tile, in_params, pad);
  } else {
    const DataCopyExtParams in_params{1u, static_cast<uint32_t>(count * sizeof(T)), 0u, 0u, 0u};
    const DataCopyPadExtParams<T> pad{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                      static_cast<T>(0)};
    DataCopyPad(pseudo_in_buf.Get<T>(), pseudo_tile, in_params, pad);
    SyncMte2ToVector();
    // Widening: the dav_c220 implementation only accepts CAST_NONE here.
    Cast(pseudo_local, pseudo_in_buf.Get<T>(), RoundMode::CAST_NONE, count);
    SyncVectorToScalar();
  }
}

// All polynomial vector operations assume finite pseudo coordinates in [0,1].
// Only two scalar values are inspected per tile; any other range takes the
// general path for that tile.
__aicore__ inline bool SplinePseudoInRange(LocalTensor<float> pseudo_local,
                                           LocalTensor<float> extrema,
                                           LocalTensor<float> reduction, uint32_t count) {
  SyncMte2ToVector();
  ReduceMin(extrema, pseudo_local, reduction, count, false);
  PipeBarrier<PIPE_V>();
  ReduceMax(extrema[8], pseudo_local, reduction, count, false);
  SyncVectorToScalar();
  return extrema.GetValue(0) >= 0.0f && extrema.GetValue(8) <= 1.0f;
}

// Opens the tile pass: resolves the plan and this core's row range from the
// kernel's own tiling scalars. Returns false when the plan is unusable or the
// core owns no rows, so the caller returns before binding a buffer.
template <typename Kernel>
__aicore__ inline bool SplineBeginTilePass(Kernel& kernel, uint32_t max_dims,
                                           uint32_t max_degree, CoreRange* range) {
  const bool usable = SplineStageReady(kernel.edges_, kernel.dims_, kernel.support_,
                                       kernel.degree_, max_dims, max_degree);
  *range = SplineCoreRange(usable, kernel.edges_, kernel.rows_per_core_);
  return range->valid;
}

// One core's tile walk: the last tile of the range is clipped to its end, and
// every tile is handed to the kernel's own ProcessTile. The kernel owns the
// buffers and the knot rows, so it stays the only state holder.
template <typename Kernel>
__aicore__ inline void SplineWalkTiles(Kernel& kernel, CoreRange range, uint32_t tile_rows) {
  for (uint64_t row0 = range.begin; row0 < range.end; row0 += tile_rows) {
    const uint32_t rows = MinU32(tile_rows, static_cast<uint32_t>(range.end - row0));
    kernel.ProcessTile(row0, rows);
  }
}

}  // namespace

#endif  // OPSGNN_EXPERIMENTAL_SPLINE_STAGE_COMMON_H
