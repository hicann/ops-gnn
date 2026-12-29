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

// Return whether every row of an (N, M) CSR matrix has non-decreasing column
// ids. `indptr` holds the N + 1 row boundaries and `indices` the E stored
// column ids. The Host validates the CSR metadata, so the inputs must start at
// 0, be non-decreasing and end at `indices.numel()`; the column ids themselves
// are only compared, not range-checked.
//
// Duplicate columns count as sorted. Empty rows, an empty graph and a single
// stored entry are sorted. The result is a host bool, so the call reads the
// device verdict back and synchronizes; there is no autograd support.
bool CsrIsSorted(const torch::Tensor& indptr, const torch::Tensor& indices);

}  // namespace opsgnn
