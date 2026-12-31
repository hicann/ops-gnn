/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPLINE_BASIS_BACKWARD_TILING_H
#define SPLINE_BASIS_BACKWARD_TILING_H

#include <cstdint>

// Shared by op_host (context->GetTilingData<SplineBasisBackwardTilingData>())
// and op_kernel (REGISTER_TILING_DEFAULT + GET_TILING_DATA). Fixed width
// fields only: the device copies this struct byte for byte.
struct SplineBasisBackwardTilingData {
  uint32_t edges;
  uint32_t dims;
  uint32_t support;
  uint32_t degree;
  uint32_t rowsPerCore;
  uint32_t tileRows;
};

#endif  // SPLINE_BASIS_BACKWARD_TILING_H
