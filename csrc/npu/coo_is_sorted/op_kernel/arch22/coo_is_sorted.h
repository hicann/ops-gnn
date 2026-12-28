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

// Per-block result slot stride in int32 words. One 64-byte cache line per
// block: AIV scalar GM stores from different cores are not coherent inside a
// line, so adjacent blocks must never write into the same line.
constexpr uint32_t kCooIsSortedFlagStride = 16;

// Packed per-block sortedness flag bits shared by device kernel and host.
constexpr int32_t kRowSortedBit = 1 << 0;
constexpr int32_t kColSortedBit = 1 << 1;

// Block count used for a COO edge list of `nnz` entries.
uint32_t CooIsSortedBlockCount(int64_t nnz);

// Launch the A2/A3 COO sortedness check on the current stream. Each block
// writes one packed int32 flag at flags[block * kCooIsSortedFlagStride]:
// kRowSortedBit = rows non-decreasing in the block, kColSortedBit = cols
// non-decreasing within equal-row runs in the block.
void CooIsSorted(const void* row, const void* col, void* flags, int64_t nnz, uint32_t blocks, bool is64,
                 aclrtStream stream);

}  // namespace opsgnn
