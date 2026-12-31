/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Bodies of the vector path of the experimental ``spline_basis_backward``
// kernel: the basis and derivative cells, the per-support product and the
// output store. Each stage is a straight vector sequence over one tile.
//
// This file is included from ``spline_basis_backward_kernel.h`` inside the
// anonymous namespace that holds ``KernelSplineBasisBackward``, so it may only
// contain the out-of-class definitions of members declared there - no namespace
// of its own and no declarations. Splitting the stages out keeps every file
// well under the 500-line header limit without duplicating the class state.
#ifndef OPSGNN_EXPERIMENTAL_SPLINE_BASIS_BACKWARD_VECTOR_IMPL_H
#define OPSGNN_EXPERIMENTAL_SPLINE_BASIS_BACKWARD_VECTOR_IMPL_H

#include "common/spline_polynomial.h"

template <typename T>
__aicore__ inline void KernelSplineBasisBackward<T>::PrepareVectorColumns(float* scales,
                                                                         uint32_t rows) {
  auto accum = accum_buf_.Get<float>();
  auto columns = column_buf_.Get<float>();
  auto u = columns[0];
  auto base = columns[column_stride_];
  auto fraction = columns[2u * column_stride_];
  auto complement = columns[3u * column_stride_];
  auto row_offsets = column_buf_.Get<int32_t>()[8u * column_stride_];
  auto gather_offsets = column_buf_.Get<uint32_t>()[8u * column_stride_];
  CreateVecIndex(row_offsets, static_cast<int32_t>(0), rows);
  PipeBarrier<PIPE_V>();
  Muls(row_offsets, row_offsets, static_cast<int32_t>(dims_ * 4u), rows);
  PipeBarrier<PIPE_V>();
  for (uint32_t d = 0; d < dims_; ++d) {
    scales[d] = static_cast<float>(knots_local_.GetValue(d)) -
        static_cast<float>(static_cast<int64_t>(degree_)) *
        static_cast<float>(static_cast<int64_t>(opened_local_.GetValue(d)));
    Gather(u, pseudo_local_, gather_offsets, d * 4u, rows);
    PipeBarrier<PIPE_V>();
    Muls(u, u, scales[d], rows);
    PipeBarrier<PIPE_V>();
    SplitFractionColumns(base, fraction, complement, u, rows);
    for (uint32_t digit = 0; digit <= degree_; ++digit) {
      WriteFactorCell(d, digit, rows);
      WriteDerivativeCell(d, digit, rows);
    }
    Duplicate(accum[d * column_stride_], 0.0f, rows);
  }
}

template <typename T>
__aicore__ inline void KernelSplineBasisBackward<T>::WriteFactorCell(uint32_t d,
                                                                    uint32_t digit,
                                                                    uint32_t rows) {
  auto columns = column_buf_.Get<float>();
  auto fraction = columns[2u * column_stride_];
  auto complement = columns[3u * column_stride_];
  auto t0 = columns[4u * column_stride_];
  auto t1 = columns[5u * column_stride_];
  auto t2 = columns[6u * column_stride_];
  auto out = fwd_buf_.Get<float>()[(d * 4u + digit) * column_stride_];
  BasisDigitCell(out, fraction, complement, t0, t1, t2, degree_, digit, rows);
}

template <typename T>
__aicore__ inline void KernelSplineBasisBackward<T>::WriteDerivativeCell(uint32_t d,
                                                                        uint32_t digit,
                                                                        uint32_t rows) {
  auto derivatives = bwd_buf_.Get<float>();
  auto columns = column_buf_.Get<float>();
  auto fraction = columns[2u * column_stride_];
  auto complement = columns[3u * column_stride_];
  auto t0 = columns[4u * column_stride_];
  auto t1 = columns[5u * column_stride_];
  auto deriv = derivatives[(d * 4u + digit) * column_stride_];
  if (degree_ == 1u) {
    Duplicate(deriv, digit == 0u ? -1.0f : 1.0f, rows);
  } else if (degree_ == 2u) {
    if (digit == 0u) {
      Adds(deriv, fraction, -1.0f, rows);
    } else if (digit == 1u) {
      Muls(t0, fraction, -2.0f, rows);
      PipeBarrier<PIPE_V>();
      Adds(deriv, t0, 1.0f, rows);
    } else {
      Adds(deriv, fraction, 0.0f, rows);
    }
  } else if (digit == 0u) {
    Muls(t0, complement, -0.5f, rows);
    PipeBarrier<PIPE_V>();
    Mul(deriv, t0, complement, rows);
  } else if (digit == 3u) {
    Mul(t0, fraction, fraction, rows);
    PipeBarrier<PIPE_V>();
    Muls(deriv, t0, 0.5f, rows);
  } else {
    Muls(t0, fraction, digit == 1u ? 3.0f : -3.0f, rows);
    Muls(t1, fraction, digit == 1u ? 4.0f : 2.0f, rows);
    PipeBarrier<PIPE_V>();
    Mul(t0, t0, fraction, rows);
    PipeBarrier<PIPE_V>();
    if (digit == 1u) {
      Sub(t0, t0, t1, rows);
    } else {
      Add(t0, t0, t1, rows);
      PipeBarrier<PIPE_V>();
      Adds(t0, t0, 1.0f, rows);
    }
    PipeBarrier<PIPE_V>();
    Muls(deriv, t0, 0.5f, rows);
  }
  PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void KernelSplineBasisBackward<T>::AccumulateVectorDerivatives(
    float* scales, uint32_t rows) {
  auto accum = accum_buf_.Get<float>();
  auto row_offsets = column_buf_.Get<int32_t>()[8u * column_stride_];
  CreateVecIndex(row_offsets, static_cast<int32_t>(0), rows);
  PipeBarrier<PIPE_V>();
  Muls(row_offsets, row_offsets, static_cast<int32_t>(support_ * 4u), rows);
  PipeBarrier<PIPE_V>();
  // Vector lanes are independent edges. Keep each edge's sum ascending in
  // support and each derivative term's product ascending in dimension.
  for (uint32_t s = 0; s < support_; ++s) {
    AccumulateSupportPoint(s, rows);
  }
  for (uint32_t d = 0; d < dims_; ++d) {
    Muls(accum[d * column_stride_], accum[d * column_stride_], scales[d], rows);
  }
  PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void KernelSplineBasisBackward<T>::AccumulateSupportPoint(uint32_t s,
                                                                           uint32_t rows) {
  auto gather_offsets = column_buf_.Get<uint32_t>()[8u * column_stride_];
  auto grad_column = column_buf_.Get<float>()[7u * column_stride_];
  uint32_t digits[4] = {};
  uint32_t rest = s;
  for (uint32_t d = 0; d < dims_; ++d) {
    digits[d] = rest % (degree_ + 1u);
    rest /= degree_ + 1u;
  }
  Gather(grad_column, grad_local_, gather_offsets, s * 4u, rows);
  PipeBarrier<PIPE_V>();
  for (uint32_t d = 0; d < dims_; ++d) {
    AccumulateDerivativeTerm(d, digits, grad_column, rows);
  }
}

template <typename T>
__aicore__ inline void KernelSplineBasisBackward<T>::AccumulateDerivativeTerm(
    uint32_t d, const uint32_t* digits, LocalTensor<float> grad_column,
    uint32_t rows) {
  auto factors = fwd_buf_.Get<float>();
  auto derivatives = bwd_buf_.Get<float>();
  auto accum = accum_buf_.Get<float>();
  auto t0 = column_buf_.Get<float>()[4u * column_stride_];
  Adds(t0, derivatives[(d * 4u + digits[d]) * column_stride_], 0.0f, rows);
  PipeBarrier<PIPE_V>();
  for (uint32_t d2 = 0; d2 < dims_; ++d2) {
    if (d2 != d) {
      Mul(t0, t0, factors[(d2 * 4u + digits[d2]) * column_stride_], rows);
      PipeBarrier<PIPE_V>();
    }
  }
  Mul(t0, t0, grad_column, rows);
  PipeBarrier<PIPE_V>();
  Add(accum[d * column_stride_], accum[d * column_stride_], t0, rows);
  PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void KernelSplineBasisBackward<T>::StoreVectorOut(uint64_t row0,
                                                                   uint32_t rows) {
  auto accum = accum_buf_.Get<float>();
  Gather(out_local_, accum, output_offsets_buf_.Get<uint32_t>(), 0u, rows * dims_);
  SyncVectorToMte3();
  GlobalTensor<float> out;
  out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_addr_) + row0 * dims_,
                      rows * dims_);
  const DataCopyExtParams params{1u, rows * dims_ * 4u, 0u, 0u, 0u};
  DataCopyPad(out, out_local_, params);
}

#endif  // OPSGNN_EXPERIMENTAL_SPLINE_BASIS_BACKWARD_VECTOR_IMPL_H
