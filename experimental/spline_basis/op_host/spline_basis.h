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

#include <tuple>

#include "torch/extension.h"

namespace opsgnn {

// PyG ``spline_basis`` on NPU: pseudo[E, D], kernel_size[D], opened[D] ->
// basis[E, S], weight_index[E, S], with S = (degree + 1) ** D. weight_index is
// int64 and every other tensor follows the dtype of ``pseudo``.
std::tuple<torch::Tensor, torch::Tensor> SplineBasis(const torch::Tensor& pseudo,
                                                    const torch::Tensor& kernel_size,
                                                    const torch::Tensor& opened,
                                                    int64_t degree);

}  // namespace opsgnn
