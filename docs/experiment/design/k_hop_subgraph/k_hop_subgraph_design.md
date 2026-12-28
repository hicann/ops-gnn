<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# k_hop_subgraph 算子设计

## 目标与语义

`ops_gnn.k_hop_subgraph` 对齐 `torch_geometric.utils.k_hop_subgraph`，在 Ascend A2/A3
（arch22 / `dav-2201`）上实现 COO 图上的 k 跳子图遍历与边过滤。输入 `edge_index` 为 `[2, E]`
的 int32/int64 COO 边表，`node_idx` 为 int / list / tuple / 一维整数张量，`num_hops` 非负；
返回 `(subset, edge_index, mapping, edge_mask)`：

- `subset`：k 跳内可达的节点升序去重列表（dtype/device 与 `edge_index` 一致）；
- `edge_index`：保留原边顺序的 `[2, K]` 过滤后边表；`relabel_nodes=True` 时重编号为 `subset` 中的位置；
- `mapping`：每个输入 `node_idx` 项到 `subset` 位置的映射（重复 seed 保留重复映射）；
- `edge_mask`：长度 `E` 的 bool 掩码。

`flow` 控制遍历方向：`source_to_target`（默认）中心为 `edge_index[1]`、邻居为 `edge_index[0]`；
`target_to_source` 中心为 `edge_index[0]`、邻居为 `edge_index[1]`。`directed=True` 使用逐跳遍历
累计的边掩码；`directed=False` 使用最终 `subset` 的诱导边掩码；`num_hops=0` 时二者分别为全 False
和 seed 子集诱导边。

## 架构与实现

仅实现 `arch22`：

- `csrc/npu/k_hop_subgraph/op_host/k_hop_subgraph.cpp`：校验 dtype/设备/shape、`flow`/`num_hops`/
  `num_nodes`、边端点与 seed 范围；`num_nodes` 省略时从最大边端点（无边图从 seed）推断；分配
  `subsetMask`/`frontierA`/`frontierB`/`preserved`/`rank` 与输出缓冲；构造 `KHopSubgraphTiling`
  和启动参数对象；内核启动后在当前 NPU stream 同步一次，读回 `(subset_size, kept_edges)` 并裁剪输出。
- `csrc/npu/k_hop_subgraph/op_kernel/arch22/k_hop_subgraph_kernel.h`：单 AIV 顺序执行：
  1. `InitializeFrontier`：把 seed 写入 `subsetMask` 与 `frontierA`；
  2. `RunHops`：逐跳交替清理/扫描 `frontierA/B`，扫描全部边，若中心在当前 frontier 则标记
     `preserved[e]` 并把邻居加入 `next` 与 `subsetMask`，frontier 为空时提前结束；
  3. `BuildSortedSubset`：顺序扫描 `0..N-1` 生成升序 `subset` 与 `rank` 映射，再按输入 seed 顺序写 `mapping`；
  4. `BuildEdges`：按原边顺序计算 `edge_mask`（directed 用 `preserved`，否则两端都在 subset），
     保留边按 `relabel` 决定是否使用 `rank` 重编号，写入 `[2, E]` 行主序暂存后由 Host 拼成 `[2, K]`。
- 内核通过 int32/int64 模板实例化 `k_hop_subgraph_int32_kernel` / `k_hop_subgraph_int64_kernel`。
- Python 层 `python/ops_gnn/k_hop_subgraph.py` 负责 `node_idx` 归一化（将 int/list/CPU Tensor
  转为与 `edge_index` 同设备同 dtype）、参数校验与 `_pybind.k_hop_subgraph` 调用。

## 验证

测试位于 `test/k_hop_subgraph/arch22/`：

- `golden.py`：纯 Python 参考实现（与 PyG 算法一致）和不变量检查；
- `test_k_hop_subgraph.py`：PyG 官方示例、int32/int64、`flow`/`directed`/`relabel_nodes` 全组合、
  显式 PyG 期望值的双向 flow 扩展与 directed/relabel 边序/映射用例、0~3 跳、重复 seed、
  空 seed、空边图、自环/平行边、非连续输入、非默认 stream 与非法参数；
- `benchmark_k_hop_subgraph.py`：随机图端到端延迟基准。
