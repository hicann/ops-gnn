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

#include <torch/extension.h>

namespace opsgnn {

// Resolve a batch of (row, col) existence queries against a CSR matrix.
//
// Every query is answered as 1 when `cols[i]` occurs in
// indices[indptr[rows[i]] .. indptr[rows[i] + 1]), and 0 otherwise. `rows` and
// `cols` must be 1-D int32/int64 tensors with the dtype and device of `indptr`
// and `indices`. They must have equal lengths, or exactly one side may hold a
// single id that is broadcast. Both sides may be empty only together.
//
// A row outside [0, numRows) is a miss; a column outside the matrix is also a
// miss. The CSR boundaries are validated on the host, the kernel scans each row
// in storage order, and duplicate edges or unsorted columns are accepted.
// The returned 1-D tensor has the query dtype and holds 0/1 values. The query
// kernel runs on the current NPU stream.
torch::Tensor CsrIsNonzero(const torch::Tensor& indptr, const torch::Tensor& indices,
                           const torch::Tensor& rows, const torch::Tensor& cols);

// Resolve one (row, col) existence query and return the result as a host bool.
//
// `row` must be in [0, numRows) and `col` in [0, numCols), matching the DGL
// scalar overload. The call synchronizes so the caller receives a Python-level
// bool. It creates a one-query pair and executes the same batch kernel as
// CsrIsNonzero, so the CSR and query dtype/device rules are identical.
bool CsrIsNonzeroScalar(const torch::Tensor& indptr, const torch::Tensor& indices,
                        int64_t row, int64_t col, int64_t numCols);

}  // namespace opsgnn
