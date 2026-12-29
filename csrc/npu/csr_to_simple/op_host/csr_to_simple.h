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

#include <optional>
#include <tuple>

#include <torch/extension.h>

namespace opsgnn {

// CSR row-wise deduplication, aligned with DGL's aten::CSRToSimple.
//
// `indptr` holds the N + 1 row boundaries, `indices` the E stored column ids and
// `data` the optional original edge ids (identity when omitted). `isSorted`
// asserts that every row is already non-decreasing; when false the rows are
// sorted by column on the NPU before the kernel passes. The result is
// `(out_indptr, out_indices, count, edge_map)`: a row-sorted CSR structure, the
// multiplicity of every output edge and the mapping from each original edge id
// to its output edge id. A provided `data` must be a permutation of [0, E).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> CsrToSimple(
    const torch::Tensor& indptr, const torch::Tensor& indices,
    const std::optional<torch::Tensor>& data, bool isSorted);

}  // namespace opsgnn
