/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPSGNN_EXPERIMENTAL_SPLINE_BASIS_KERNEL_H
#define OPSGNN_EXPERIMENTAL_SPLINE_BASIS_KERNEL_H

// Device kernel for the PyG `spline_basis` operator.
//
// FP32 D<=4/S<=81 evaluates per-dimension polynomial columns with vector
// instructions, then Gather expands them to support products. The index is
// computed with exact int32 multiply/add and widened to int64. Wide knot
// products and pseudo outside [0,1] use the original scalar implementation.
// FP16/BF16 retain FP32 scalar math and Cast only at the UB boundary.
//
// The kernel is a template on the element type; the arch entry instantiates it
// for float / half / bfloat16_t, so the dtype never reaches the device code.
// Round modes follow the dav_c220 vector conversion implementation:
// low precision -> float supports only CAST_NONE, float -> low precision uses
// CAST_RINT (vconv_f322f16r / vconv_f322bf16r).

#include "kernel_operator.h"

#include <type_traits>

#include "common/spline_kernel_common.h"
#include "common/spline_stage_common.h"
#include "spline_basis/op_host/spline_basis_tiling.h"

// The directive lives in its own header so no kernel header places one
// before an #include; the shared headers above stay unaffected.
#include "common/spline_ascendc.h"

// The fraction-column split is used by the digit loop below, so the shared
// polynomial cells have to be visible before the class definition.
#include "common/spline_polynomial.h"

namespace {

constexpr uint32_t kMaxDims = 12;
constexpr uint32_t kMaxDegree = 3;

// Per-row scratch of the general path: fraction, knot base and mixed-radix
// stride of every dimension plus the forward basis value of every digit.
// Declared at namespace scope so the out-of-class definitions in the
// ``_stage_impl.h`` companion can name it.
struct RowTables {
  float fraction[kMaxDims] = {};
  int64_t base[kMaxDims] = {};
  int64_t stride[kMaxDims] = {};
  float fwd[kMaxDims][kMaxDegree + 1] = {};
};

// T is the floating point type of every dtype-parameterised role (pseudo in,
// basis out). Inside a class template the discarded if constexpr branch is not
// instantiated, so the FP32 instantiation never sees the low precision
// DataCopyPad / Cast calls and vice versa.
template <typename T>
class KernelSplineBasis {
 public:
  static constexpr bool kLowPrecision = !std::is_same<T, float>::value;

  // The TPipe lives in the entry function; the kernel only borrows it.
  __aicore__ inline explicit KernelSplineBasis(TPipe& pipe) : pipe_(&pipe) {}

  __aicore__ inline void Init(GM_ADDR pseudo, GM_ADDR kernel_size,
                              GM_ADDR opened, GM_ADDR basis,
                              GM_ADDR weight_index,
                              SplineBasisTilingData tiling) {
    edges_ = tiling.edges;
    dims_ = tiling.dims;
    support_ = tiling.support;
    degree_ = tiling.degree;
    rows_per_core_ = tiling.rowsPerCore;
    tile_rows_ = tiling.tileRows;

    pseudo_addr_ = pseudo;
    basis_addr_ = basis;
    index_addr_ = weight_index;
    tile_rows_ = SplinePrepareStage(kernel_size_gm_, opened_gm_, kernel_size, opened, dims_,
                                    tile_rows_);

    // Nothing to compute and no UB worth reserving.
    if (!SplineStageReady(edges_, dims_, support_, degree_, kMaxDims, kMaxDegree)) {
      return;
    }
    InitStageBuffers();
    InitExpansionBuffers();
  }

  // Both passes read the knot vector and the wrapped flag once per tile, and
  // both stages share the float pseudo tile.
  __aicore__ inline void InitStageBuffers() {
    pipe_->InitBuffer(kernel_size_buf_, AlignUp32(dims_ * 8u));
    pipe_->InitBuffer(opened_buf_, AlignUp32(dims_));
    pipe_->InitBuffer(index_buf_, AlignUp32(tile_rows_ * support_ * 8u));
    pipe_->InitBuffer(pseudo_buf_, AlignUp32(tile_rows_ * dims_ * 4u));
    if constexpr (kLowPrecision) {
      pipe_->InitBuffer(
          pseudo_in_buf_,
          AlignUp32(tile_rows_ * dims_ * sizeof(T)));
      pipe_->InitBuffer(basis_stage_buf_,
                        AlignUp32(tile_rows_ * support_ * 4u));
      pipe_->InitBuffer(
          basis_out_buf_,
          AlignUp32(tile_rows_ * support_ * sizeof(T)));
    } else {
      pipe_->InitBuffer(basis_buf_, AlignUp32(tile_rows_ * support_ * 4u));
    }
  }

  // The FP32 fast path reserves its polynomial tables only inside the envelope
  // the vector expansion was validated for. Other shapes keep just the stage
  // buffers above and take the general path.
  __aicore__ inline void InitExpansionBuffers() {
    if constexpr (kLowPrecision) {
      return;
    }
    if (dims_ > 4u || support_ > 81u) {
      return;
    }
    vector_expand_ = true;
    vector_stride_ = AlignUp32(tile_rows_ * support_ * 4u) / 4u;
    column_stride_ = AlignUp32(tile_rows_ * 4u) / 4u;
    // Reserve four polynomial digits per dimension, as the host does.
    pipe_->InitBuffer(factor_buf_, column_stride_ * dims_ * 4u * 4u);
    pipe_->InitBuffer(contribution_buf_, column_stride_ * dims_ * 4u * 4u);
    pipe_->InitBuffer(offset_buf_, dims_ * vector_stride_ * 4u);
    pipe_->InitBuffer(scratch_buf_, vector_stride_ * 4u);
    pipe_->InitBuffer(index_sum_buf_, vector_stride_ * 4u);
    pipe_->InitBuffer(column_buf_, 16u * column_stride_ * 4u);
    pipe_->InitBuffer(mask_buf_, AlignUp32((tile_rows_ + 7u) / 8u));
  }

  __aicore__ inline void Process() {
    CoreRange range;
    if (!SplineBeginTilePass(*this, kMaxDims, kMaxDegree, &range)) {
      return;
    }
    BindBasisBuffers();
    LoadStageParams();
    PlanVectorExpand();
    SplineWalkTiles(*this, range, tile_rows_);
  }

  // FP32 writes straight into the compute buffer; low precision stages the
  // float result and converts once on the way out. The knot rows and the
  // wrapped flag are bound here as well, so every stage reads them as members.
  __aicore__ inline void BindBasisBuffers() {
    index_local_ = index_buf_.Get<int64_t>();
    pseudo_local_ = pseudo_buf_.Get<float>();
    knots_local_ = kernel_size_buf_.Get<int64_t>();
    opened_local_ = opened_buf_.Get<uint8_t>();
    if constexpr (kLowPrecision) {
      pseudo_in_local_ = pseudo_in_buf_.Get<T>();
      basis_stage_local_ = basis_stage_buf_.Get<float>();
      basis_out_local_ = basis_out_buf_.Get<T>();
      basis_write_ = basis_stage_local_;
    } else {
      basis_local_ = basis_buf_.Get<float>();
      basis_write_ = basis_local_;
    }
  }

  __aicore__ inline void LoadStageParams() {
    SplineLoadStageParams(knots_local_, opened_local_, kernel_size_gm_, opened_gm_, dims_);
  }

  // Gather operates on 32-bit elements. Keep wide knot products on the original
  // int64 path, including the exact original modulo handling.
  __aicore__ inline void PlanVectorExpand() {
    if constexpr (kLowPrecision) {
      return;
    } else {
      if (!vector_expand_) {
        return;
      }
      int64_t product = 1;
      for (uint32_t d = 0; d < dims_; ++d) {
        const int64_t knot = knots_local_.GetValue(d);
        // base+digit stays exactly representable as float. With knot>degree
        // and pseudo in [0,1], at most one subtraction implements modulo.
        if (knot <= static_cast<int64_t>(degree_) ||
            knot > 16777212LL || knot > 2147483647LL / product) {
          vector_expand_ = false;
          return;
        }
        product *= knot;
      }
      PrepareExpansionOffsets();
    }
  }

  __aicore__ inline void ProcessTile(uint64_t row0, uint32_t rows) {
    LoadPseudoTile(row0, rows);
    if constexpr (!kLowPrecision) {
      // FP32 keeps the single dependency of the validated path.
      SyncMte2ToScalar();
      if (vector_expand_ && VectorInputInRange(rows)) {
        ExpandVector(row0, rows, knots_local_, opened_local_);
        PipeBarrier<PIPE_ALL>();
        return;
      }
    }

    ComputeScalarRows(rows, knots_local_, opened_local_);
    StoreBasisTile(row0, rows);

    // The next tile reuses the same UB buffers; serialising here is the
    // deliberate correctness choice for this port.
    PipeBarrier<PIPE_ALL>();
  }

  // The general path walks one row at a time; its per-row tables live on the
  // stack and are rebuilt for every row.
  __aicore__ inline void ComputeScalarRows(uint32_t rows,
                                           LocalTensor<int64_t> kernel_size_local,
                                           LocalTensor<uint8_t> opened_local) {
    for (uint32_t r = 0; r < rows; ++r) {
      RowTables tables;
      BuildRowTables(r, kernel_size_local, opened_local, tables);
      ExpandSupportRow(r, tables, kernel_size_local);
    }
  }

  // Per-dimension fraction, knot base and mixed-radix stride, plus the forward
  // basis value of every digit of that dimension.
  __aicore__ inline void BuildRowTables(uint32_t r,
                                        LocalTensor<int64_t> kernel_size_local,
                                        LocalTensor<uint8_t> opened_local,
                                        RowTables& tables) {
    int64_t running = 1;
    for (uint32_t d = 0; d < dims_; ++d) {
      const int64_t kernel = kernel_size_local.GetValue(d);
      const int64_t degree_signed = static_cast<int64_t>(degree_);
      const int64_t opened_flag =
          static_cast<int64_t>(opened_local.GetValue(d));
      // Subtract in int64 first: the CPU reference evaluates
      // kernel - degree * opened before rounding to float, so kernels above
      // 2^24 keep their exact difference instead of rounding the operands.
      const float scale =
          static_cast<float>(kernel - degree_signed * opened_flag);
      const float u = pseudo_local_.GetValue(r * dims_ + d) * scale;
      SplitFloor(u, tables.base[d], tables.fraction[d]);
      for (uint32_t j = 0; j <= degree_; ++j) {
        tables.fwd[d][j] = BasisForward(tables.fraction[d], j, degree_);
      }
      tables.stride[d] = running;
      running *= kernel;
    }
  }

  // The support index is a mixed-radix counter: each digit contributes one
  // basis factor and one wrapped knot index.
  __aicore__ inline void ExpandSupportRow(uint32_t r, const RowTables& tables,
                                          LocalTensor<int64_t> kernel_size_local) {
    for (uint32_t s = 0; s < support_; ++s) {
      float value = 1.0f;
      int64_t index = 0;
      uint32_t rest = s;
      for (uint32_t d = 0; d < dims_; ++d) {
        const uint32_t digit = rest % (degree_ + 1u);
        rest /= (degree_ + 1u);
        value *= tables.fwd[d][digit];
        const int64_t kernel = kernel_size_local.GetValue(d);
        // The host rejects kernel_size <= 0, so the divisor below is never
        // chosen; the guard only keeps the modulo well formed for the
        // analyser instead of relying on an upstream invariant.
        const int64_t divisor = kernel > 0 ? kernel : 1;
        int64_t mixed = (tables.base[d] + static_cast<int64_t>(digit)) % divisor;
        if (mixed < 0) {
          mixed += divisor;
        }
        index += mixed * tables.stride[d];
      }
      basis_write_.SetValue(r * support_ + s, value);
      index_local_.SetValue(r * support_ + s, index);
    }
  }
  // Lane d of the vector expansion reads the digit table of dimension d at
  // `(row * 4 + digit) * column_stride`. This table turns that into the flat
  // element offset Gather needs; the row prefix stays invariant per tile.
  __aicore__ inline void PrepareExpansionOffsets() {
    uint32_t power = 1u;
    for (uint32_t d = 0; d < dims_; ++d) {
      FillDimensionOffsets(d, power);
      power *= degree_ + 1u;
    }
    // ExpandVector uses a prefix for the final partial tile. This row table
    // is invariant across tiles and occupies columns untouched by its math.
    auto row_offsets = column_buf_.Get<int32_t>()[8u * column_stride_];
    CreateVecIndex(row_offsets, static_cast<int32_t>(0), tile_rows_);
    PipeBarrier<PIPE_V>();
    Muls(row_offsets, row_offsets, static_cast<int32_t>(dims_ * 4u), tile_rows_);
    PipeBarrier<PIPE_ALL>();
  }

  // Offsets of one dimension: the mixed-radix digit of every lane, times the
  // column pitch, biased by that dimension's slot in the digit tables.
  __aicore__ inline void FillDimensionOffsets(uint32_t d, uint32_t power);

  // All polynomial vector operations assume finite pseudo coordinates in
  // [0,1]. Only two scalar values are inspected per tile; any unsupported
  // range takes the original general path for that tile.
  __aicore__ inline bool VectorInputInRange(uint32_t rows) {
    auto columns = column_buf_.Get<float>();
    auto extrema = columns[14u * column_stride_];
    auto reduction = scratch_buf_.Get<float>();
    return SplinePseudoInRange(pseudo_local_, extrema, reduction, rows * dims_);
  }

  // Compute each per-edge polynomial only once. Vector Gather expands it to
  // the support product; integer Gather/Add preserves exact weight indices.
  // Multiplication order and the stable scalar polynomial expressions match
  // the general path. This is not a reassociated or approximate polynomial.
  __aicore__ inline void ExpandVector(uint64_t row0, uint32_t rows,
                                      LocalTensor<int64_t> knots,
                                      LocalTensor<uint8_t> opened) {
    int64_t stride = 1;
    for (uint32_t d = 0; d < dims_; ++d) {
      const int64_t knot = knots.GetValue(d);
      const float scale = static_cast<float>(knot) -
          static_cast<float>(static_cast<int64_t>(degree_)) *
          static_cast<float>(static_cast<int64_t>(opened.GetValue(d)));
      ExpandDimension(d, knot, scale, stride, rows);
      stride *= knot;
    }
    ExpandSupportProduct(row0, rows);
  }

  // Fractional coordinate, wrapped base and every digit cell of one dimension.
  // The whole column set stays live in UB until the support product is built.
  __aicore__ inline void ExpandDimension(uint32_t d, int64_t knot, float scale,
                                         int64_t stride, uint32_t rows) {
    auto columns = column_buf_.Get<float>();
    auto u = columns[0];
    auto base = columns[column_stride_];
    auto fraction = columns[2u * column_stride_];
    auto complement = columns[3u * column_stride_];
    Gather(u, pseudo_local_, column_buf_.Get<uint32_t>()[8u * column_stride_],
           d * 4u, rows);
    PipeBarrier<PIPE_V>();
    Muls(u, u, scale, rows);
    PipeBarrier<PIPE_V>();
    SplitFractionColumns(base, fraction, complement, u, rows);
    for (uint32_t digit = 0; digit <= degree_; ++digit) {
      WriteDigitCell(d, digit, knot, stride, rows);
    }
  }

  // One (dimension, digit) cell: the polynomial value and the exact wrapped
  // knot index contribution.
  __aicore__ inline void WriteDigitCell(uint32_t d, uint32_t digit, int64_t knot,
                                        int64_t stride, uint32_t rows);

  // Product over dimensions of the digit factors, and the integer sum of the
  // per-dimension index contributions.
  __aicore__ inline void ExpandSupportProduct(uint64_t row0, uint32_t rows) {
    auto factors = factor_buf_.Get<float>();
    auto contributions = contribution_buf_.Get<int32_t>();
    auto offsets = offset_buf_.Get<uint32_t>();
    auto scratch = scratch_buf_.Get<float>();
    auto scratch_int = scratch_buf_.Get<int32_t>();
    auto index_sum = index_sum_buf_.Get<int32_t>();
    const uint32_t count = rows * support_;
    Duplicate(basis_local_, 1.0f, count);
    Duplicate(index_sum, static_cast<int32_t>(0), count);
    PipeBarrier<PIPE_V>();
    for (uint32_t d = 0; d < dims_; ++d) {
      Gather(scratch, factors, offsets[d * vector_stride_], 0u, count);
      PipeBarrier<PIPE_V>();
      Mul(basis_local_, basis_local_, scratch, count);
      PipeBarrier<PIPE_V>();
      Gather(scratch_int, contributions, offsets[d * vector_stride_], 0u, count);
      PipeBarrier<PIPE_V>();
      Add(index_sum, index_sum, scratch_int, count);
      PipeBarrier<PIPE_V>();
    }
    Cast(index_local_, index_sum, RoundMode::CAST_NONE, count);
    StoreExpandedTile(row0, count);
  }

  __aicore__ inline void StoreExpandedTile(uint64_t row0, uint32_t count) {
    SyncVectorToMte3();
    GlobalTensor<float> basis_out;
    basis_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(basis_addr_) +
                                  row0 * support_, count);
    GlobalTensor<int64_t> index_out;
    index_out.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(index_addr_) +
                                  row0 * support_, count);
    const DataCopyExtParams bp{1u, count * 4u, 0u, 0u, 0u};
    const DataCopyExtParams ip{1u, count * 8u, 0u, 0u, 0u};
    DataCopyPad(basis_out, basis_local_, bp);
    DataCopyPad(index_out, index_local_, ip);
  }
  __aicore__ inline void LoadPseudoTile(uint64_t row0, uint32_t rows) {
    SplineLoadPseudoTile<T>(pseudo_local_, pseudo_in_buf_, pseudo_addr_, row0, dims_, rows);
  }

  __aicore__ inline void StoreBasisTile(uint64_t row0, uint32_t rows) {
    const uint32_t count = rows * support_;
    GlobalTensor<T> basis_tile;
    basis_tile.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(basis_addr_) +
            static_cast<uint64_t>(row0) * support_,
        static_cast<uint64_t>(count));
    GlobalTensor<int64_t> index_out_tile;
    index_out_tile.SetGlobalBuffer(
        reinterpret_cast<__gm__ int64_t*>(index_addr_) +
            static_cast<uint64_t>(row0) * support_,
        static_cast<uint64_t>(count));
    const DataCopyExtParams index_out_params{
        1u, static_cast<uint32_t>(count * 8u), 0u, 0u, 0u};
    if constexpr (kLowPrecision) {
      SyncScalarToVector();
      // Narrowing: nearest rounding is CAST_RINT on dav_c220.
      Cast(basis_out_local_, basis_stage_local_, RoundMode::CAST_RINT, count);
      SyncVectorToMte3();
      const DataCopyExtParams out_params{
          1u, static_cast<uint32_t>(count * sizeof(T)), 0u, 0u, 0u};
      DataCopyPad(basis_tile, basis_out_local_, out_params);
      // weight_index is produced by scalar SetValue, so it needs its own
      // S->MTE3 dependency; V->MTE3 above only covers the basis.
      SyncScalarToMte3();
    } else {
      // One S->MTE3 covers both scalar written outputs.
      SyncScalarToMte3();
      const DataCopyExtParams out_params{
          1u, static_cast<uint32_t>(count * 4u), 0u, 0u, 0u};
      DataCopyPad(basis_tile, basis_local_, out_params);
    }
    DataCopyPad(index_out_tile, index_local_, index_out_params);
  }

  uint32_t edges_ = 0;
  uint32_t dims_ = 0;
  uint32_t support_ = 0;
  uint32_t degree_ = 0;
  uint32_t rows_per_core_ = 0;
  uint32_t tile_rows_ = 1;
  bool vector_expand_ = false;
  uint32_t vector_stride_ = 0;
  uint32_t column_stride_ = 0;
  GM_ADDR pseudo_addr_ = nullptr;
  GM_ADDR basis_addr_ = nullptr;
  GM_ADDR index_addr_ = nullptr;
  TPipe* pipe_ = nullptr;
  TBuf<TPosition::VECCALC> kernel_size_buf_;
  TBuf<TPosition::VECCALC> opened_buf_;
  TBuf<TPosition::VECCALC> pseudo_in_buf_;
  TBuf<TPosition::VECCALC> pseudo_buf_;
  TBuf<TPosition::VECCALC> basis_buf_;
  TBuf<TPosition::VECCALC> basis_stage_buf_;
  TBuf<TPosition::VECCALC> basis_out_buf_;
  TBuf<TPosition::VECCALC> index_buf_;
  TBuf<TPosition::VECCALC> factor_buf_;
  TBuf<TPosition::VECCALC> contribution_buf_;
  TBuf<TPosition::VECCALC> offset_buf_;
  TBuf<TPosition::VECCALC> scratch_buf_;
  TBuf<TPosition::VECCALC> index_sum_buf_;
  TBuf<TPosition::VECCALC> column_buf_;
  TBuf<TPosition::VECCALC> mask_buf_;
  GlobalTensor<int64_t> kernel_size_gm_;
  GlobalTensor<uint8_t> opened_gm_;
  LocalTensor<int64_t> knots_local_;
  LocalTensor<uint8_t> opened_local_;
  LocalTensor<float> pseudo_local_;
  LocalTensor<float> basis_local_;
  LocalTensor<float> basis_stage_local_;
  LocalTensor<float> basis_write_;
  LocalTensor<int64_t> index_local_;
  LocalTensor<T> pseudo_in_local_;
  LocalTensor<T> basis_out_local_;
};

#include "spline_basis/op_kernel/common/spline_basis_stage_impl.h"

}  // namespace

#endif  // OPSGNN_EXPERIMENTAL_SPLINE_BASIS_KERNEL_H
