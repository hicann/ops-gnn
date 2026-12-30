/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Brings the AscendC names that the experimental kernel bodies use into scope.
//
// The kernels are written against the unqualified AscendC API, so every kernel
// header needs this directive. Keeping it in its own header means no kernel
// header places a using-directive before an #include (G.INC.08), because this
// file has no include after the directive: the shared headers keep resolving
// their own names, and the kernel bodies still see the same set of names.
#ifndef OPSGNN_EXPERIMENTAL_SPLINE_ASCENDC_H
#define OPSGNN_EXPERIMENTAL_SPLINE_ASCENDC_H

#include "kernel_operator.h"

using namespace AscendC;

#endif  // OPSGNN_EXPERIMENTAL_SPLINE_ASCENDC_H
