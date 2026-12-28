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

// DGL `COOIsSorted` on Ascend NPU: returns (row_sorted, col_sorted) as host
// booleans. Lists with at most one edge are trivially sorted. `col_sorted` is
// false whenever `row_sorted` is false, and true only when rows are
// non-decreasing and columns are non-decreasing inside every equal-row run.
std::tuple<bool, bool> coo_is_sorted(const torch::Tensor& row, const torch::Tensor& col);

}  // namespace opsgnn
