/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Bodies of the two widest stages of the experimental ``spline_basis`` kernel:
// the digit-offset table of the vector expansion and the per-digit polynomial
// cell. Both are straight vector sequences with no state of their own.
//
// This file is included from ``spline_basis_kernel.h`` inside the anonymous
// namespace that holds ``KernelSplineBasis``, so it may only contain the
// out-of-class definitions of members declared there - no namespace of its own
// and no declarations. Splitting them out keeps every file well under the
// 500-line header limit without duplicating the class state.
#ifndef OPSGNN_EXPERIMENTAL_SPLINE_BASIS_STAGE_IMPL_H
#define OPSGNN_EXPERIMENTAL_SPLINE_BASIS_STAGE_IMPL_H

#include "common/spline_polynomial.h"

template <typename T>
__aicore__ inline void KernelSplineBasis<T>::FillDimensionOffsets(uint32_t d, uint32_t power) {
  auto lanes = scratch_buf_.Get<float>();
  auto rows = basis_buf_.Get<float>();
  auto digits = index_sum_buf_.Get<float>();
  auto integer = index_buf_.Get<int32_t>();
  auto offsets = offset_buf_.Get<int32_t>();
  const uint32_t count = tile_rows_ * support_;
  CreateVecIndex(lanes, 0.0f, count);
  Duplicate(digits, static_cast<float>(static_cast<int32_t>(support_)), count);
  PipeBarrier<PIPE_V>();
  Div(rows, lanes, digits, count);
  PipeBarrier<PIPE_V>();
  Cast(rows, rows, RoundMode::CAST_FLOOR, count);
  PipeBarrier<PIPE_V>();
  Muls(digits, rows, static_cast<float>(static_cast<int32_t>(support_)), count);
  PipeBarrier<PIPE_V>();
  Sub(lanes, lanes, digits, count);
  Duplicate(digits, static_cast<float>(static_cast<int32_t>(power)), count);
  PipeBarrier<PIPE_V>();
  Div(lanes, lanes, digits, count);
  PipeBarrier<PIPE_V>();
  Cast(lanes, lanes, RoundMode::CAST_FLOOR, count);
  Duplicate(digits, static_cast<float>(static_cast<int32_t>(degree_ + 1u)), count);
  PipeBarrier<PIPE_V>();
  Div(digits, lanes, digits, count);
  PipeBarrier<PIPE_V>();
  Cast(digits, digits, RoundMode::CAST_FLOOR, count);
  PipeBarrier<PIPE_V>();
  Muls(digits, digits, static_cast<float>(static_cast<int32_t>(degree_ + 1u)), count);
  PipeBarrier<PIPE_V>();
  Sub(lanes, lanes, digits, count);
  PipeBarrier<PIPE_V>();
  Muls(lanes, lanes, static_cast<float>(static_cast<int32_t>(column_stride_)), count);
  PipeBarrier<PIPE_V>();
  Add(lanes, lanes, rows, count);
  PipeBarrier<PIPE_V>();
  Adds(lanes, lanes, static_cast<float>(static_cast<int32_t>(d * 4u * column_stride_)), count);
  PipeBarrier<PIPE_V>();
  Muls(lanes, lanes, 4.0f, count);
  PipeBarrier<PIPE_V>();
  Cast(integer, lanes, RoundMode::CAST_RINT, count);
  PipeBarrier<PIPE_V>();
  Adds(offsets[d * vector_stride_], integer, static_cast<int32_t>(0), count);
  PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void KernelSplineBasis<T>::WriteDigitCell(uint32_t d, uint32_t digit, int64_t knot,
                                                            int64_t stride, uint32_t rows) {
  auto factors = factor_buf_.Get<float>();
  auto contributions = contribution_buf_.Get<int32_t>();
  auto columns = column_buf_.Get<float>();
  auto base = columns[column_stride_];
  auto fraction = columns[2u * column_stride_];
  auto complement = columns[3u * column_stride_];
  auto t0 = columns[4u * column_stride_];
  auto t1 = columns[5u * column_stride_];
  auto t2 = columns[6u * column_stride_];
  auto corrected = columns[7u * column_stride_];
  auto out = factors[(d * 4u + digit) * column_stride_];
  BasisDigitCell(out, fraction, complement, t0, t1, t2, degree_, digit, rows);
  Adds(t0, base, static_cast<float>(static_cast<int32_t>(digit)), rows);
  PipeBarrier<PIPE_V>();
  // base+digit is an exact nonnegative integer below 2*knot. Clamp
  // (value-(knot-1)) to [0,1] for an exact wrap indicator. This avoids
  // device-specific packing/advance rules for float comparison masks.
  Adds(corrected, t0, -static_cast<float>(knot - 1), rows);
  PipeBarrier<PIPE_V>();
  Maxs(corrected, corrected, 0.0f, rows);
  PipeBarrier<PIPE_V>();
  Mins(corrected, corrected, 1.0f, rows);
  PipeBarrier<PIPE_V>();
  Muls(corrected, corrected, static_cast<float>(knot), rows);
  PipeBarrier<PIPE_V>();
  Sub(t1, t0, corrected, rows);
  PipeBarrier<PIPE_V>();
  auto contribution = contributions[(d * 4u + digit) * column_stride_];
  Cast(contribution, t1, RoundMode::CAST_RINT, rows);
  PipeBarrier<PIPE_V>();
  Muls(contribution, contribution, static_cast<int32_t>(stride), rows);
  PipeBarrier<PIPE_V>();
}

#endif  // OPSGNN_EXPERIMENTAL_SPLINE_BASIS_STAGE_IMPL_H
