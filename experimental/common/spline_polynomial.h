/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Device-side B-spline basis cell shared by the experimental kernels.
//
// The forward kernel and both backward kernels evaluate the same cubic basis,
// so the closed forms below live here instead of in one copy per kernel. The
// expression order, the temporary reuse and the barrier placement are part of
// the published instruction sequence: every product is formed before it is
// added, and the stable scalar polynomial expressions are reproduced exactly.
// This is not a reassociated or approximate polynomial.
#ifndef OPSGNN_EXPERIMENTAL_SPLINE_POLYNOMIAL_H
#define OPSGNN_EXPERIMENTAL_SPLINE_POLYNOMIAL_H

#include "kernel_operator.h"

namespace {

// Split the scaled coordinate ``u`` into its floored base and the fractional
// part, and form the complement ``1 - fraction`` every digit cell needs. Each
// step is separated because the next statement reads what the previous one
// wrote; the barrier placement is part of the published sequence.
__aicore__ inline void SplitFractionColumns(LocalTensor<float> base, LocalTensor<float> fraction,
                                            LocalTensor<float> complement, LocalTensor<float> u,
                                            uint32_t rows) {
  Cast(base, u, RoundMode::CAST_FLOOR, rows);
  PipeBarrier<PIPE_V>();
  Sub(fraction, u, base, rows);
  PipeBarrier<PIPE_V>();
  Muls(complement, fraction, -1.0f, rows);
  PipeBarrier<PIPE_V>();
  Adds(complement, complement, 1.0f, rows);
  PipeBarrier<PIPE_V>();
}

// Degree 2: one cardinal cell (midpoint) and the two quadratic weights.
__aicore__ inline void QuadraticDigitCell(LocalTensor<float> out, LocalTensor<float> fraction,
                                          LocalTensor<float> complement, LocalTensor<float> t0,
                                          uint32_t digit, uint32_t rows) {
  if (digit == 1u) {
    Muls(t0, fraction, -1.0f, rows);
    PipeBarrier<PIPE_V>();
    Mul(t0, t0, fraction, rows);
    PipeBarrier<PIPE_V>();
    Add(t0, t0, fraction, rows);
    PipeBarrier<PIPE_V>();
    Adds(out, t0, 0.5f, rows);
  } else {
    auto v = digit == 0u ? complement : fraction;
    Muls(t0, v, 0.5f, rows);
    PipeBarrier<PIPE_V>();
    Mul(out, t0, v, rows);
  }
}

// Degree 3, digits 0 and 3: the symmetric v^3 / 6 cell.
__aicore__ inline void CubicOuterDigitCell(LocalTensor<float> out, LocalTensor<float> fraction,
                                           LocalTensor<float> complement,
                                           LocalTensor<float> t0, uint32_t digit,
                                           uint32_t rows) {
  auto v = digit == 0u ? complement : fraction;
  Mul(t0, v, v, rows);
  PipeBarrier<PIPE_V>();
  Mul(t0, t0, v, rows);
  PipeBarrier<PIPE_V>();
  Muls(out, t0, 1.0f / 6.0f, rows);
}

// Degree 3, digits 1 and 2: the inner cells, written as the difference of the
// two products so the order of every multiply and add stays explicit.
__aicore__ inline void CubicInnerDigitCell(LocalTensor<float> out, LocalTensor<float> fraction,
                                           LocalTensor<float> t0, LocalTensor<float> t1,
                                           LocalTensor<float> t2, uint32_t digit,
                                           uint32_t rows) {
  const float first = digit == 1u ? 3.0f : -3.0f;
  Muls(t0, fraction, first, rows);
  PipeBarrier<PIPE_V>();
  Mul(t0, t0, fraction, rows);
  Muls(t1, fraction, digit == 1u ? 6.0f : 3.0f, rows);
  PipeBarrier<PIPE_V>();
  Mul(t0, t0, fraction, rows);
  Mul(t1, t1, fraction, rows);
  PipeBarrier<PIPE_V>();
  if (digit == 1u) {
    Sub(t0, t0, t1, rows);
    PipeBarrier<PIPE_V>();
    Adds(t0, t0, 4.0f, rows);
  } else {
    Add(t0, t0, t1, rows);
    Muls(t2, fraction, 3.0f, rows);
    PipeBarrier<PIPE_V>();
    Add(t0, t0, t2, rows);
    PipeBarrier<PIPE_V>();
    Adds(t0, t0, 1.0f, rows);
  }
  PipeBarrier<PIPE_V>();
  Muls(out, t0, 1.0f / 6.0f, rows);
}

// ``out = F_digit(fraction)`` for the degrees the operator accepts, evaluated
// for every row of the tile. ``complement`` holds ``1 - fraction``.
// ``t0``..``t2`` are the caller's scratch columns and are clobbered.
__aicore__ inline void BasisDigitCell(LocalTensor<float> out, LocalTensor<float> fraction,
                                      LocalTensor<float> complement, LocalTensor<float> t0,
                                      LocalTensor<float> t1, LocalTensor<float> t2,
                                      uint32_t degree, uint32_t digit, uint32_t rows) {
  if (degree == 1u) {
    Adds(out, digit == 0u ? complement : fraction, 0.0f, rows);
  } else if (degree == 2u) {
    QuadraticDigitCell(out, fraction, complement, t0, digit, rows);
  } else if (digit == 0u || digit == 3u) {
    CubicOuterDigitCell(out, fraction, complement, t0, digit, rows);
  } else {
    CubicInnerDigitCell(out, fraction, t0, t1, t2, digit, rows);
  }
  PipeBarrier<PIPE_V>();
}

}  // namespace

#endif  // OPSGNN_EXPERIMENTAL_SPLINE_POLYNOMIAL_H
