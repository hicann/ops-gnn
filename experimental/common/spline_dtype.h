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

// Element type of the spline operator family. The kernel instantiation of every
// launch entry is selected from this value on the host, so a build contains the
// three floating point variants and no kernel tests the dtype at run time.
namespace opsgnn {
namespace experimental {
namespace spline {

enum class SplineDType { kFloat32 = 0, kFloat16 = 1, kBfloat16 = 2 };

}  // namespace spline
}  // namespace experimental
}  // namespace opsgnn
