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

#include "random_walk_tiling.h"

namespace opsgnn {

// Migrated A2/A3 random_walk kernel launcher. random_walk.cpp owns the two
// __global__ entry symbols and the <<<>>> launch; the Host calls this single
// function on the current stream. The kernel class itself is in
// random_walk_kernel.h.
void LaunchRandomWalk(const void* rowptr, const void* col, const void* start, void* random,
                      void* walks, void* edge_ids, void* flags, bool wide_index,
                      const RandomWalkTilingData& tiling, uint32_t blocks, aclrtStream stream);

}  // namespace opsgnn
