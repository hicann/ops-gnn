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

#include <torch/extension.h>

#include <cstdint>
#include <string>
#include <tuple>

namespace opsgnn {

struct KHopSubgraphOptions {
    int64_t num_hops = 0;
    bool relabel_nodes = false;
    int64_t num_nodes = -1;
    std::string flow = "source_to_target";
    bool directed = false;
};

using KHopSubgraphResult = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>;

// PyG-compatible k-hop subgraph extraction on Ascend NPU.
// Returns (subset, edge_index, mapping, edge_mask).
KHopSubgraphResult KHopSubgraph(const torch::Tensor& node_idx,
                                const torch::Tensor& edge_index,
                                const KHopSubgraphOptions& options);

}  // namespace opsgnn
