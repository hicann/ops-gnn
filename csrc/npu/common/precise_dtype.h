/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <ATen/ATen.h>

namespace opsgnn {
// Tensor::to(Double) in torch_npu 2.7 may silently choose Float32. Allocate
// the requested dtype explicitly and copy on the same device instead.
inline at::Tensor as_double(const at::Tensor& source) {
  if (source.scalar_type() == at::kDouble) return source;
  auto result = at::empty_like(source, source.options().dtype(at::kDouble));
  result.copy_(source);
  TORCH_CHECK(result.scalar_type() == at::kDouble && result.device() == source.device(),
              "NPU precise computation requires an actual device Double tensor");
  return result;
}
}  // namespace opsgnn
