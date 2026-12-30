<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# spline_basis 设计说明

## 语义

`basis[e, s] = prod_d B_d(frac_d, k_mod_d)`，`weight_index[e, s]` 为按维度
展开的权重行号。`scale_d = kernel_size[d] - degree * opened[d]`，
`u_d = pseudo[e, d] * scale_d`，`k_mod_d = (s / (degree+1)**d) % (degree+1)`。

接口：`ops_gnn.experimental.spline_basis`，详见
[api_reference](../../../../docs/zh/api_reference.md#experimental-算子)。

## 形状与约束

| 张量 | 形状 | dtype |
|---|---|---|
| 浮点输入/输出 | 见上表语义 | FP32 / FP16 / BF16，同一 dtype 与设备 |
| 索引 | int64 | 与边数一致 |

约束：所有张量必须在同一 NPU 设备上且为 strided 布局；非连续输入由封装层
`contiguous()` 拷贝；不满足的 dtype/形状/维度在主机侧 `TORCH_CHECK` 拒绝，
不做静默回退。`E == 0` 按算子语义返回（basis/weighting 家族直接返回空输出，
`weighting_backward_weight` 仍需启动内核零填充非空输出）。

## 设备实现

设备侧按 `tileRows` 行分批：每批装入 pseudo 行、kernel_size（8B）、opened（1B），
先算四个多项式列，再用 `Gather` 展开到 support 维；索引用 int32 乘加后拓宽为 int64。
`degree=1/2/3`、`D<=12`、`support<=4096` 全部走同一模板；`D<=4 且 support<=81` 时
启用列复用快路径（`tileRows<=512`），其余走通用路径（`tileRows` 由 UB 预算推导）。

## Tiling

tiling 字段：`edges, dims, support, degree, rowsPerCore, tileRows`。核心数取
AIV 数并按 `E` 截断，`rowsPerCore = ceil(E / blockDim)`；UB 预算为容量的 3/4，
按 `RowBytes`/`AlignedTileBytes` 双向校验，保证 `InitBuffer` 实际占用不超预算。

## 精度

FP32 直接把输入读入 float 缓冲；FP16/BF16 增加低精度输入/输出缓冲，
在 UB 边界 Cast，累加与多项式计算始终为 FP32，输出一次 RINT 舍入。

## 架构

`arch22`（A2/A3，dav-2201）与 `arch35`（950，dav-3510）共享
`op_kernel/common/spline_basis_kernel.h`，各自只提供三个 dtype 的入口和 launch；
kernel 内以 `__NPU_ARCH__ == 3510` 区分 950 的寄存器向量路径。宿主侧 tiling
不区分架构，UB 容量与 AIV 数从 `PlatformAscendCManager` 查询。

## 测试

`test/experimental/spline_basis/{arch22,arch35}/`：指数与 CPU float64 参考
逐元素精确比较，basis 按 mixed tolerance 的 99% 准则比较；覆盖 degree 1-3、
D=1..4、空边集、非连续输入与非法 dtype/degree/维度。

测试命令：

```bash
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis/ -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis/arch22/benchmark_spline_basis.py --iter 50
```
