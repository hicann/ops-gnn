/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// A2/A3 (dav-2201) compilation unit of ``spline_basis_backward``: the entry and the launch
// switch are shared with the other architecture through op_kernel/common, so
// this unit only pins the architecture and includes that header.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/spline_basis_backward.cpp must be compiled for dav-2201"
#endif

#include "spline_basis_backward/op_kernel/common/spline_basis_backward_entry.h"
