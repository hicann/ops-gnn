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

namespace opsgnn {

// Check every row of a CSR matrix for non-decreasing column ids on the current
// NPU stream. `failure` points to one int32 slot that the Host initializes to
// zero; any violating thread sets it to a nonzero value. The Host validates
// the CSR metadata before calling, so `indptr` starts at 0, is non-decreasing
// and ends at `nnz`.
template <typename IdT>
void LaunchCsrIsSorted(aclrtStream stream, const IdT* indptr, const IdT* indices,
                       int32_t* failure, int64_t numRows, int64_t nnz);

}  // namespace opsgnn
