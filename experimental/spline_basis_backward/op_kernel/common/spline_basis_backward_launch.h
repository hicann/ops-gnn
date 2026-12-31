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

#include <acl/acl.h>
#include <cstdint>

#include "spline_basis_backward/op_host/spline_basis_backward_tiling.h"
#include "common/spline_dtype.h"

namespace opsgnn {

// Host entry of ``spline_basis_backward``: validates nothing here, sizes nothing here; the caller
// has already built the tiling and picked the block count. This translation unit
// only selects the element type of the kernel and launches it on ``stream``.
// basis 反向：grad_basis + pseudo -> grad_pseudo.
void LaunchSplineBasisBackward(
    const void* grad_basis,
    const void* pseudo,
    const int64_t* kernel_size,
    const uint8_t* opened,
    void* grad_pseudo,
    const SplineBasisBackwardTilingData& tiling, uint32_t blocks,
    experimental::spline::SplineDType dtype, aclrtStream stream);

}  // namespace opsgnn
