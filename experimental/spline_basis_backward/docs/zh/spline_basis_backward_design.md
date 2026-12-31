<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# spline_basis_backward 设计说明

## 语义

`grad_pseudo[e, d] = scale_d * sum_s grad_basis[e, s] * dB/du(frac_d, k_mod_d) * prod_{j!=d} B_j(frac_j, k_mod_j)`。

接口：`ops_gnn.experimental.spline_basis_backward`，详见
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

每个 tile 装入 grad_basis 行与 pseudo 行，按维度广播：先算当前维的导数/前向
多项式，再对其它维累乘，最后沿 support 维做归约。`D<=4` 的快路径把每个 support
的乘子打包进转置缓冲，减少重复 gather；索引相关运算不参与反向。

## Tiling

字段与 basis 相同，`tileRows` 上限为 128（快路径）；grad_basis 必须为
`[E, S]`，S 由 degree 与 D 推导，主机侧先校验再计算 tiling。

## 精度

与 basis 相同：低精度只改变 UB 边界，导数计算保持 FP32。

## 架构

`arch22`（A2/A3，dav-2201）与 `arch35`（950，dav-3510）共享
`op_kernel/common/spline_basis_backward_kernel.h`，各自只提供三个 dtype 的入口和 launch；
kernel 内以 `__NPU_ARCH__ == 3510` 区分 950 的寄存器向量路径。宿主侧 tiling
不区分架构，UB 容量与 AIV 数从 `PlatformAscendCManager` 查询。

## 测试

与 basis 相同目录结构；另外用 `basis` 前向 + autograd 的 float64 梯度交叉
校验显式反向 API。

测试命令：

```bash
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward/ -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis_backward/arch22/benchmark_spline_basis_backward.py --iter 50
```
