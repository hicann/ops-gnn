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

// Resolve one CSR (row, col) existence query per output element on the current
// NPU stream. One SIMT thread owns one query, reading the row boundary pair
// from `indptr` and scanning [begin, end) of `indices`.
//
// `indptr` holds numRows + 1 boundaries and `indices` the stored columns. The
// rows/cols arrays hold 1-D query ids; rowStride or colStride is 0 when the
// matching side is broadcast from its single element. A row outside
// [0, numRows) is treated as a miss. Out-of-range row ends and negative starts
// are clamped defensively by the kernel; the host validates the CSR metadata
// before launching.
//
// `out` receives numQueries elements with the 32/64-bit index type IdT: 1 for
// a hit and 0 for a miss. The caller launches on the current NPU stream.
template <typename IdT>
void LaunchCsrIsNonzero(uint32_t blocks, aclrtStream stream, const IdT* indptr,
                        const IdT* indices, const IdT* rows, const IdT* cols, IdT* out,
                        uint32_t numRows, uint32_t nnz, uint32_t numQueries, uint32_t rowStride,
                        uint32_t colStride);

}  // namespace opsgnn
