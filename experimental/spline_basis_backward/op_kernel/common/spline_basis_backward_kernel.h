/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPSGNN_EXPERIMENTAL_SPLINE_BASIS_BACKWARD_KERNEL_H
#define OPSGNN_EXPERIMENTAL_SPLINE_BASIS_BACKWARD_KERNEL_H

// Device kernel for the PyG `spline_basis_backward` operator.
//
// grad_pseudo[e, d] = scale_d * sum_s grad_basis[e, s]
//                                 * B'(frac_d, k_mod_d)
//                                 * prod_{d2 != d} B(frac_d2, k_mod_d2)
// with k_mod_x = (s / (degree+1)**x) % (degree+1).
//
// FP32 D<=4/S<=81 evaluates polynomial columns and support reductions with
// vector lanes spanning edges. Every output keeps ascending support order
// and ascending factor dimension order. Other shapes keep the scalar path.
// grad_basis and pseudo rows are copied straight into float buffers. Only the
// FP16/BF16 combinations allocate the low precision input buffers and the
// output buffer and bridge them with Cast; the maths still runs entirely in
// FP32. The branch is compile time (std::is_same on the entry's element type
// macro), so FP32 pays neither the extra UB nor an extra Cast.
//
// Round modes follow the dav_c220 vector conversion implementation: low
// precision -> float supports only CAST_NONE, float -> low precision uses
// CAST_RINT.

#include "kernel_operator.h"

#include <type_traits>

#include "common/spline_kernel_common.h"
#include "common/spline_stage_common.h"
#include "spline_basis_backward/op_host/spline_basis_backward_tiling.h"

// The directive lives in its own header so no kernel header places one
// before an #include; the shared headers above stay unaffected.
#include "common/spline_ascendc.h"

namespace {

constexpr uint32_t kMaxDims = 12;
constexpr uint32_t kMaxDegree = 3;

// Compile-time mixed-radix shape for the specialised backward path. Only the
// high-support combinations measured slower than the frozen auto baseline are
// instantiated; every other shape keeps the generic runtime path below. The
// per-edge arithmetic in ComputeRowFixed is copied verbatim from
// ComputeRowGeneric, so only the radix and the loop trip counts become
// compile-time constants: the reduction over s stays ascending and the fwd
// multiply chain over d2 stays in its original order, which keeps the FP32
// result bitwise reproducible.
constexpr uint32_t PowU32(uint32_t base, uint32_t exp) {
  return exp == 0u ? 1u : base * PowU32(base, exp - 1u);
}

template <uint32_t D, uint32_t P>
struct FixedBasisShape {
  static_assert(D >= 1u && D <= kMaxDims, "fixed dims out of range");
  static_assert(P >= 1u && P <= kMaxDegree, "fixed degree out of range");
  static constexpr uint32_t kDims = D;
  static constexpr uint32_t kDegree = P;
  static constexpr uint32_t kBase = P + 1u;
  static constexpr uint32_t kSupport = PowU32(kBase, D);
};

// The dispatch checks dims, degree and support together. The host computes
// support = (degree+1)**dims, so all three agree for the instantiations below;
// checking all three keeps the specialised path from being selected if that
// host invariant ever changes.
template <uint32_t D, uint32_t P>
__aicore__ inline bool MatchesFixedShape(uint32_t dims, uint32_t degree,
                                         uint32_t support) {
  using Shape = FixedBasisShape<D, P>;
  return dims == Shape::kDims && degree == Shape::kDegree &&
         support == Shape::kSupport;
}

// T is the floating point type of every dtype-parameterised role (grad_basis,
// pseudo in, grad_pseudo out). Inside a class template the discarded
// if constexpr branch is not instantiated, so the FP32 instantiation never sees
// the low precision DataCopyPad / Cast calls and vice versa. The registered
// combinations always give these three roles the same type.
template <typename T>
class KernelSplineBasisBackward {
 public:
  static constexpr bool kLowPrecision = !std::is_same<T, float>::value;

  // The TPipe lives in the entry function; the kernel only borrows it.
  __aicore__ inline explicit KernelSplineBasisBackward(TPipe& pipe)
      : pipe_(&pipe) {}

  __aicore__ inline void Init(GM_ADDR grad_basis, GM_ADDR pseudo,
                              GM_ADDR kernel_size, GM_ADDR opened,
                              GM_ADDR grad_pseudo,
                              SplineBasisBackwardTilingData tiling) {
    edges_ = tiling.edges;
    dims_ = tiling.dims;
    support_ = tiling.support;
    degree_ = tiling.degree;
    rows_per_core_ = tiling.rowsPerCore;
    tile_rows_ = tiling.tileRows;

    grad_basis_addr_ = grad_basis;
    pseudo_addr_ = pseudo;
    out_addr_ = grad_pseudo;
    tile_rows_ = SplinePrepareStage(kernel_size_gm_, opened_gm_, kernel_size, opened, dims_,
                                    tile_rows_);

    // Nothing to compute and no UB worth reserving.
    if (!SplineStageReady(edges_, dims_, support_, degree_, kMaxDims, kMaxDegree)) {
      return;
    }
    InitStageBuffers();
    InitVectorBuffers();
  }

  // The knot vector and the wrapped flag are read once per tile by both paths.
  __aicore__ inline void InitStageBuffers() {
    pipe_->InitBuffer(kernel_size_buf_, AlignUp32(dims_ * 8u));
    pipe_->InitBuffer(opened_buf_, AlignUp32(dims_));
    if constexpr (kLowPrecision) {
      pipe_->InitBuffer(
          grad_in_buf_,
          AlignUp32(tile_rows_ * support_ * sizeof(T)));
      pipe_->InitBuffer(grad_buf_, AlignUp32(tile_rows_ * support_ * 4u));
      pipe_->InitBuffer(
          pseudo_in_buf_,
          AlignUp32(tile_rows_ * dims_ * sizeof(T)));
      pipe_->InitBuffer(pseudo_buf_, AlignUp32(tile_rows_ * dims_ * 4u));
      pipe_->InitBuffer(out_buf_, AlignUp32(tile_rows_ * dims_ * 4u));
      pipe_->InitBuffer(
          out_low_buf_,
          AlignUp32(tile_rows_ * dims_ * sizeof(T)));
    } else {
      pipe_->InitBuffer(grad_buf_, AlignUp32(tile_rows_ * support_ * 4u));
      pipe_->InitBuffer(pseudo_buf_, AlignUp32(tile_rows_ * dims_ * 4u));
      pipe_->InitBuffer(out_buf_, AlignUp32(tile_rows_ * dims_ * 4u));
    }
  }

  // The FP32 fast path reserves its polynomial columns only inside the envelope
  // the vector expansion was validated for; other shapes take the general path.
  __aicore__ inline void InitVectorBuffers() {
    if constexpr (kLowPrecision) {
      return;
    }
    if (dims_ > 4u || support_ > 81u) {
      return;
    }
    vector_rows_ = true;
    column_stride_ = AlignUp32(tile_rows_ * 4u) / 4u;
    pipe_->InitBuffer(fwd_buf_, 4u * dims_ * column_stride_ * 4u);
    pipe_->InitBuffer(bwd_buf_, 4u * dims_ * column_stride_ * 4u);
    pipe_->InitBuffer(accum_buf_, dims_ * column_stride_ * 4u);
    pipe_->InitBuffer(column_buf_, 12u * column_stride_ * 4u);
    pipe_->InitBuffer(output_offsets_buf_, AlignUp32(tile_rows_ * dims_ * 4u));
  }

  __aicore__ inline void Process() {
    CoreRange range;
    if (!SplineBeginTilePass(*this, kMaxDims, kMaxDegree, &range)) {
      return;
    }
    BindTileBuffers();
    LoadStageParams();
    PlanVectorRows();
    SplineWalkTiles(*this, range, tile_rows_);
  }

  // The knot rows and the wrapped flag are bound together with the tile
  // buffers, so every stage below reads them as members.
  __aicore__ inline void BindTileBuffers() {
    grad_local_ = grad_buf_.Get<float>();
    pseudo_local_ = pseudo_buf_.Get<float>();
    out_local_ = out_buf_.Get<float>();
    knots_local_ = kernel_size_buf_.Get<int64_t>();
    opened_local_ = opened_buf_.Get<uint8_t>();
    if constexpr (kLowPrecision) {
      grad_in_local_ = grad_in_buf_.Get<T>();
      pseudo_in_local_ = pseudo_in_buf_.Get<T>();
      out_low_local_ = out_low_buf_.Get<T>();
    }
  }

  __aicore__ inline void LoadStageParams() {
    SplineLoadStageParams(knots_local_, opened_local_, kernel_size_gm_, opened_gm_, dims_);
  }

  // The vector path needs every knot representable as a float digit count and
  // a plain 0/1 opened flag; anything else keeps the general path.
  __aicore__ inline void PlanVectorRows() {
    if constexpr (kLowPrecision) {
      return;
    } else {
      if (!vector_rows_) {
        return;
      }
      for (uint32_t d = 0; d < dims_; ++d) {
        const int64_t knot = knots_local_.GetValue(d);
        if (knot < 1 || knot > 16777212LL || opened_local_.GetValue(d) > 1u) {
          vector_rows_ = false;
          return;
        }
      }
      PrepareOutputOffsets();
    }
  }

  __aicore__ inline void ProcessTile(uint64_t row0, uint32_t rows) {
    LoadGradTile(row0, rows);
    LoadPseudoTile(row0, rows);
    if constexpr (!kLowPrecision) {
      // FP32 keeps the single dependency of the validated path: both rows are
      // copied first and the scalar unit waits once.
      SyncMte2ToScalar();
      if (vector_rows_ && VectorInputInRange(rows)) {
        ComputeVectorTile(row0, rows);
        PipeBarrier<PIPE_ALL>();
        return;
      }
    }

    ComputeScalarRows(rows, knots_local_, opened_local_);
    StoreOutTile(row0, rows);
    PipeBarrier<PIPE_ALL>();
  }

  // The fixed-shape specialisations keep the published instruction sequence;
  // every other tiling falls back to the general per-row scan.
  __aicore__ inline void ComputeScalarRows(uint32_t rows,
                                           LocalTensor<int64_t> kernel_size_local,
                                           LocalTensor<uint8_t> opened_local) {
    for (uint32_t r = 0; r < rows; ++r) {
      if (MatchesFixedShape<3u, 3u>(dims_, degree_, support_)) {
        ComputeRowFixed<3u, 3u>(r, kernel_size_local, opened_local);
      } else if (MatchesFixedShape<4u, 2u>(dims_, degree_, support_)) {
        ComputeRowFixed<4u, 2u>(r, kernel_size_local, opened_local);
      } else {
        ComputeRowGeneric(r, kernel_size_local, opened_local);
      }
    }
  }

  __aicore__ inline void PrepareOutputOffsets() {
    const uint32_t count = tile_rows_ * dims_;
    // Before the first input copy, grad_buf has at least tile*D elements
    // (support>=D). The other packed buffers are equally large.
    auto lanes = grad_buf_.Get<float>();
    auto row = out_buf_.Get<float>();
    auto dim = pseudo_buf_.Get<float>();
    auto offsets = output_offsets_buf_.Get<int32_t>();
    CreateVecIndex(lanes, 0.0f, count);
    Duplicate(dim, static_cast<float>(static_cast<int32_t>(dims_)), count);
    PipeBarrier<PIPE_V>();
    Div(row, lanes, dim, count);
    PipeBarrier<PIPE_V>();
    Cast(row, row, RoundMode::CAST_FLOOR, count);
    PipeBarrier<PIPE_V>();
    Muls(dim, row, static_cast<float>(static_cast<int32_t>(dims_)), count);
    PipeBarrier<PIPE_V>();
    Sub(dim, lanes, dim, count);
    PipeBarrier<PIPE_V>();
    Muls(dim, dim, static_cast<float>(static_cast<int32_t>(column_stride_)), count);
    PipeBarrier<PIPE_V>();
    Add(lanes, dim, row, count);
    PipeBarrier<PIPE_V>();
    Muls(lanes, lanes, 4.0f, count);
    PipeBarrier<PIPE_V>();
    Cast(offsets, lanes, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline bool VectorInputInRange(uint32_t rows) {
    auto columns = column_buf_.Get<float>();
    auto extrema = columns[10u * column_stride_];
    auto reduction = columns[0];
    return SplinePseudoInRange(pseudo_local_, extrema, reduction, rows * dims_);
  }

  // Vector path: one lane per edge. The per-dimension polynomial cells are
  // built once, then every support point multiplies one derivative cell by the
  // remaining dimension factors and accumulates into that dimension's column.
  __aicore__ inline void ComputeVectorTile(uint64_t row0, uint32_t rows) {
    float scales[4] = {};
    PrepareVectorColumns(scales, rows);
    AccumulateVectorDerivatives(scales, rows);
    StoreVectorOut(row0, rows);
  }

  // Fraction, wrapped base and both polynomial cells of one dimension, plus the
  // zeroed derivative accumulator of that dimension.
  __aicore__ inline void PrepareVectorColumns(float* scales, uint32_t rows);

  // One (dimension, digit) basis cell of the forward polynomial.
  __aicore__ inline void WriteFactorCell(uint32_t d, uint32_t digit,
                                         uint32_t rows);

  // One (dimension, digit) basis cell of the first derivative.
  __aicore__ inline void WriteDerivativeCell(uint32_t d, uint32_t digit,
                                             uint32_t rows);

  // Every support point contributes one derivative-cell product per dimension.
  __aicore__ inline void AccumulateVectorDerivatives(float* scales, uint32_t rows);

  __aicore__ inline void AccumulateSupportPoint(uint32_t s, uint32_t rows);

  __aicore__ inline void AccumulateDerivativeTerm(uint32_t d,
                                                  const uint32_t* digits,
                                                  LocalTensor<float> grad_column,
                                                  uint32_t rows);

  __aicore__ inline void StoreVectorOut(uint64_t row0, uint32_t rows);

  __aicore__ inline void LoadGradTile(uint64_t row0, uint32_t rows) {
    const uint32_t count = rows * support_;
    GlobalTensor<T> grad_tile;
    grad_tile.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(grad_basis_addr_) +
            static_cast<uint64_t>(row0) * support_,
        static_cast<uint64_t>(count));
    if constexpr (kLowPrecision) {
      const DataCopyExtParams in_params{
          1u, static_cast<uint32_t>(count * sizeof(T)), 0u, 0u,
          0u};
      const DataCopyPadExtParams<T> pad{
          false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
          static_cast<T>(0)};
      DataCopyPad(grad_in_local_, grad_tile, in_params, pad);
      SyncMte2ToVector();
      Cast(grad_local_, grad_in_local_, RoundMode::CAST_NONE, count);
      SyncVectorToScalar();
    } else {
      const DataCopyExtParams in_params{
          1u, static_cast<uint32_t>(count * 4u), 0u, 0u, 0u};
      const DataCopyPadExtParams<float> pad{false, static_cast<uint8_t>(0),
                                            static_cast<uint8_t>(0), 0.0f};
      DataCopyPad(grad_local_, grad_tile, in_params, pad);
    }
  }

  __aicore__ inline void LoadPseudoTile(uint64_t row0, uint32_t rows) {
    SplineLoadPseudoTile<T>(pseudo_local_, pseudo_in_buf_, pseudo_addr_, row0, dims_, rows);
  }

  __aicore__ inline void StoreOutTile(uint64_t row0, uint32_t rows) {
    const uint32_t count = rows * dims_;
    GlobalTensor<T> out_tile;
    out_tile.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(out_addr_) +
            static_cast<uint64_t>(row0) * dims_,
        static_cast<uint64_t>(count));
    if constexpr (kLowPrecision) {
      SyncScalarToVector();
      Cast(out_low_local_, out_local_, RoundMode::CAST_RINT, count);
      SyncVectorToMte3();
      const DataCopyExtParams out_params{
          1u, static_cast<uint32_t>(count * sizeof(T)), 0u, 0u,
          0u};
      DataCopyPad(out_tile, out_low_local_, out_params);
    } else {
      SyncScalarToMte3();
      const DataCopyExtParams out_params{
          1u, static_cast<uint32_t>(count * 4u), 0u, 0u, 0u};
      DataCopyPad(out_tile, out_local_, out_params);
    }
  }

  // Generic runtime path, unchanged from the validated abbf1d03 source. dims_,
  // degree_ and support_ stay runtime values, so the mixed radix and the loop
  // trip counts are not known to the compiler.
  __aicore__ inline void ComputeRowGeneric(
      uint32_t r, LocalTensor<int64_t> kernel_size_local,
      LocalTensor<uint8_t> opened_local) {
    float fraction[kMaxDims];
    float scale[kMaxDims];
    float fwd[kMaxDims][kMaxDegree + 1];
    float bwd[kMaxDims][kMaxDegree + 1];
    float accum[kMaxDims];
    for (uint32_t d = 0; d < dims_; ++d) {
      accum[d] = 0.0f;
      const int64_t kernel = kernel_size_local.GetValue(d);
      const int64_t degree_signed = static_cast<int64_t>(degree_);
      const int64_t opened_flag =
          static_cast<int64_t>(opened_local.GetValue(d));
      // Subtract in int64 first, matching the CPU reference rounding order.
      scale[d] =
          static_cast<float>(kernel - degree_signed * opened_flag);
      const float u = pseudo_local_.GetValue(r * dims_ + d) * scale[d];
      int64_t integer = 0;
      SplitFloor(u, integer, fraction[d]);
      for (uint32_t j = 0; j <= degree_; ++j) {
        fwd[d][j] = BasisForward(fraction[d], j, degree_);
        bwd[d][j] = BasisBackward(fraction[d], j, degree_);
      }
    }

    for (uint32_t s = 0; s < support_; ++s) {
      uint32_t digit[kMaxDims];
      uint32_t rest = s;
      for (uint32_t d = 0; d < dims_; ++d) {
        digit[d] = rest % (degree_ + 1u);
        rest /= (degree_ + 1u);
      }
      const float grad = grad_local_.GetValue(r * support_ + s);
      for (uint32_t d = 0; d < dims_; ++d) {
        float term = bwd[d][digit[d]];
        for (uint32_t d2 = 0; d2 < dims_; ++d2) {
          if (d2 != d) {
            term *= fwd[d2][digit[d2]];
          }
        }
        accum[d] += term * grad;
      }
    }

    for (uint32_t d = 0; d < dims_; ++d) {
      out_local_.SetValue(r * dims_ + d, accum[d] * scale[d]);
    }
  }

  // Specialised path for one compile-time (dims, degree). Same statements and
  // operand order as ComputeRowGeneric with the constants substituted, so the
  // floating point result is identical while the constant radix and trip
  // counts let the compiler unroll and strength-reduce the scalar body.
  template <uint32_t D, uint32_t P>
  __aicore__ inline void ComputeRowFixed(
      uint32_t r, LocalTensor<int64_t> kernel_size_local,
      LocalTensor<uint8_t> opened_local) {
    using Shape = FixedBasisShape<D, P>;
    float fraction[Shape::kDims];
    float scale[Shape::kDims];
    float fwd[Shape::kDims][Shape::kDegree + 1u];
    float bwd[Shape::kDims][Shape::kDegree + 1u];
    float accum[Shape::kDims];
    for (uint32_t d = 0; d < Shape::kDims; ++d) {
      accum[d] = 0.0f;
      const int64_t kernel = kernel_size_local.GetValue(d);
      const int64_t degree_signed = static_cast<int64_t>(Shape::kDegree);
      const int64_t opened_flag =
          static_cast<int64_t>(opened_local.GetValue(d));
      // Subtract in int64 first, matching the CPU reference rounding order.
      scale[d] =
          static_cast<float>(kernel - degree_signed * opened_flag);
      const float u =
          pseudo_local_.GetValue(r * Shape::kDims + d) * scale[d];
      int64_t integer = 0;
      SplitFloor(u, integer, fraction[d]);
      for (uint32_t j = 0; j <= Shape::kDegree; ++j) {
        fwd[d][j] = BasisForward(fraction[d], j, Shape::kDegree);
        bwd[d][j] = BasisBackward(fraction[d], j, Shape::kDegree);
      }
    }

    for (uint32_t s = 0; s < Shape::kSupport; ++s) {
      uint32_t digit[Shape::kDims];
      uint32_t rest = s;
      for (uint32_t d = 0; d < Shape::kDims; ++d) {
        digit[d] = rest % Shape::kBase;
        rest /= Shape::kBase;
      }
      const float grad = grad_local_.GetValue(r * Shape::kSupport + s);
      for (uint32_t d = 0; d < Shape::kDims; ++d) {
        float term = bwd[d][digit[d]];
        for (uint32_t d2 = 0; d2 < Shape::kDims; ++d2) {
          if (d2 != d) {
            term *= fwd[d2][digit[d2]];
          }
        }
        accum[d] += term * grad;
      }
    }

    for (uint32_t d = 0; d < Shape::kDims; ++d) {
      out_local_.SetValue(r * Shape::kDims + d, accum[d] * scale[d]);
    }
  }

  uint32_t edges_ = 0;
  uint32_t dims_ = 0;
  uint32_t support_ = 0;
  uint32_t degree_ = 0;
  uint32_t rows_per_core_ = 0;
  uint32_t tile_rows_ = 1;
  bool vector_rows_ = false;
  uint32_t column_stride_ = 0;
  GM_ADDR grad_basis_addr_ = nullptr;
  GM_ADDR pseudo_addr_ = nullptr;
  GM_ADDR out_addr_ = nullptr;
  TPipe* pipe_ = nullptr;
  TBuf<TPosition::VECCALC> kernel_size_buf_;
  TBuf<TPosition::VECCALC> opened_buf_;
  TBuf<TPosition::VECCALC> grad_in_buf_;
  TBuf<TPosition::VECCALC> grad_buf_;
  TBuf<TPosition::VECCALC> pseudo_in_buf_;
  TBuf<TPosition::VECCALC> pseudo_buf_;
  TBuf<TPosition::VECCALC> out_buf_;
  TBuf<TPosition::VECCALC> out_low_buf_;
  TBuf<TPosition::VECCALC> fwd_buf_;
  TBuf<TPosition::VECCALC> bwd_buf_;
  TBuf<TPosition::VECCALC> accum_buf_;
  TBuf<TPosition::VECCALC> column_buf_;
  TBuf<TPosition::VECCALC> output_offsets_buf_;
  GlobalTensor<int64_t> kernel_size_gm_;
  GlobalTensor<uint8_t> opened_gm_;
  LocalTensor<int64_t> knots_local_;
  LocalTensor<uint8_t> opened_local_;
  LocalTensor<float> grad_local_;
  LocalTensor<float> pseudo_local_;
  LocalTensor<float> out_local_;
  LocalTensor<T> grad_in_local_;
  LocalTensor<T> pseudo_in_local_;
  LocalTensor<T> out_low_local_;
};

#include "spline_basis_backward/op_kernel/common/spline_basis_backward_vector_impl.h"

}  // namespace

#endif  // OPSGNN_EXPERIMENTAL_SPLINE_BASIS_BACKWARD_KERNEL_H
