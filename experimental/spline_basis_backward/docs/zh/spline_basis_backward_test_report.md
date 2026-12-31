<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# `spline_basis_backward` 测试报告（experimental）

本报告记录 experimental 算子 `spline_basis_backward`（样条基函数对 pseudo 的梯度）在 arch22（A2/A3，dav-2201）
与 arch35（950，dav-3510）两份实现上的正确性与性能数据。数据取自源项目
`pytorch_spline_conv_npu` 同批六算子测试轮次中与本算子相关的部分；计算内核与
tiling 逻辑迁入本仓库 `ops_gnn.experimental` 时逐行保留，迁移版本的目标机复测
命令见第 6 节。

## 1. 覆盖范围

| 项目 | 内容 |
|---|---|
| 算子 | `spline_basis_backward`（样条基函数对 pseudo 的梯度） |
| 架构 | arch22：A2/A3（dav-2201）；arch35：950（dav-3510） |
| dtype | FP32 / FP16 / BF16，索引恒为 int64 |
| 场景数 | 本算子包含在源库每 dtype 268 项、合计 804 项场景中 |
| 补充用例 | 全族 211 项（本算子相关：basis 82 项） |

## 2. 正确性结果

- 全族 804/804 场景通过（268 × 3 dtype），本算子为其中之一。参考值为相同输入的
  CPU FP64 计算；basis 的 `weight_index` 逐元素精确比较，浮点输出按 CANN 混合精度
  标准以 99% 元素落入容差为通过（FP32 `atol=2^-13, rtol=1e-2`，FP16
  `2^-10, 0.1`，BF16 `2^-7, 0.1`）。
- 补充用例 211 项（basis 82 项 为本算子相关项）全部通过，覆盖大 support、窄/宽通道、
  重复索引、空输入与边界 knot。
- 集成：上游 CPU 测试 19 项、原生 NPU API/自动求导 21 项、PyG 模型 3 项通过；
  59 项 API 测试通过；host tiling 检查 1461/1461 通过；测试过程未加载 Triton。
- 950（Ascend950PR_957b、CANN 9.2.0、torch 2.9.0+cpu、torch-npu 2.9.0.post7）
  六算子 OPP 与 wheel 隔离构建安装后，804 项场景与 59 项 API 测试同样通过；该轮
  为可用性验证，未测 950 相对 H200 的性能。PyG 集成只在 910B 历史轮次执行。
- 口径说明：804 项与 211 项补充用例来自 910B1 源库 OPP 路径（7.1）；950 侧另在
  direct launch 路径上用本仓库用例跑了一轮（7.2），两者互为补充。

## 3. 性能结果

性能倍数 = H200 耗时 / Ascend 耗时，大于 1 表示快于 H200。

### 3.1 910B（Ascend910B1，CANN 9.0，FP32，固定源码 `3038bb2`）

| 算子 | ≥0.1×H200 | 范围 | 几何平均 |
|---|---:|---:|---:|
| basis 反向 | 6/6 | 0.548–1.686× | 1.098× |

全族 44/44 条用例达到 0.1×，其中 22/44 达到 0.4×。计时口径为
`msprof op --aic-metrics=BasicInfo --launch-count=121 --warm-up=20`，取 launch 21
之后的 100 次 Task Duration 均值，不含公开 API 主机开销。

### 3.2 950（Ascend950PR，CANN 9.2.0，FP32，源码 `0a32e7d`）

目标为 0.2×H200，三轮完整测量逐条取最慢值（不做最快值挑选）。

| 算子 | ≥0.2×H200 | 范围 | 几何平均 |
|---|---:|---:|---:|
| basis 反向 | 7/7 | 0.410–1.481× | 0.796× |

全族 50/50 达标，最紧用例 0.20283×（时延余量约 1.40%）。计时使用任务方提供的
50 行脚本：预热 20 次、调用 100 次，`perf_counter` 加边界同步，属于端到端墙钟
口径，因此包含主机侧开销。

## 4. 优化要点

- `spline_basis_backward`：与 basis 族共用分数展开与 knot 表，反向复用同一列布局。

## 5. 迁移到本仓库的变化

| 项目 | 源项目 | 本仓库 |
|---|---|---|
| 接入形式 | ACLNN + 单一 OPP 包 | `ops_gnn.experimental`，direct launch |
| 入口 | 生成的 ACLNN wrapper + `GET_TILING_DATA` | 三个 dtype 的 `<<<>>>` 入口，tiling 结构体按值传入 |
| tiling | `gert::TilingContext` + `platform_ascendc::PlatformAscendC` | `at::Tensor` 元数据 + `PlatformAscendCManager` |
| 工作空间 | OPP 统一分配（含 SDK 预留） | 仅 dWeight 部分表路径分配，SDK 预留区在前 |
| 计算内核 | Ascend C kernel | 原样保留，arch22/arch35 共用 `op_kernel/common` |

kernel 主体与 tiling 数值逻辑逐行保留，差异只在接入层。上表可作为迁移实现的
预期性能；实际数值需在目标机用第 6 节命令复测并登记。

## 6. 复测命令

```bash
# arch22（A2/A3）
NPU_ARCH=dav-2201 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis_backward/arch22/benchmark_spline_basis_backward.py --iter 50

# arch35（950）
NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis_backward/arch35/benchmark_spline_basis_backward.py --iter 50

# 可选：host 侧值域校验（引入主机同步，不参与数值计时）
SPLINE_NPU_VALIDATE_VALUES=1 NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward -q
```

## 7. 真机验证记录

### 7.1 A2/A3（910B1）源库 OPP 轮次（2026-10-12）

环境：Ascend910B1、CANN 9.0、torch 2.9.0+cpu、torch-npu 2.9.0.post2，固定源码
`3038bb2`、FP32/FP16/BF16。该轮在源项目里用 OPP/ACLNN 构建完成（不是本仓库的
direct launch 入口），结果随代码一起迁移过来，可作为 arch22 内核与 tiling 逻辑
的基线。原始数据为源库的 `performance/h200-910b-20261012.json` 与
`performance/correctness-910b-20261012.json`：

- 正确性：FP32/FP16/BF16 各 268/268 通过，共 804 项；补充用例 basis 82、
  weighting 94、dWeight 35 全部通过；上游 CPU 19 项、原生 NPU 21 项、PyG 3 项
  通过；测试过程未加载 Triton。
- 性能：全族 44/44 条用例达到 0.1×H200，其中 22/44 达到 0.4×；本算子几何平均
  见 3.1。
- 该轮覆盖的是源库 `ascend910b` OPP 注册。本仓库把接入层换成 direct launch 后，
  arch22 入口仍需在 910B 上按第 6 节复跑一次，现状见 7.3。

### 7.2 950（2026-12-14）

环境：Ascend950DT（dav-3510），CANN 9.1.0，torch 2.7.1 + torch_npu 2.7.1.post4，
bisheng 15.0.5。由于该 CANN 版本上有 5 个与本次改动无关的既有 kernel 编译失败，
改为只对本批算子单独构建：arch35 内核按仓库 `npu_kernel_target` 的同一套
`bisheng --asc-aicore-lang --npu-arch=dav-3510` 参数编译，host 侧按 `_pybind` 的
同一套 g++ 参数编译，再链接成最小 pybind 模块做功能比对。

- 本算子的 arch35 内核与 host 编译单元 0 error（仅 `(GM_ADDR)` 转换的
  `-Wignored-attributes` 告警，与仓库既有算子一致）。
- 仓库自带用例在假 `ops_gnn` 包下运行：`NPU_ARCH=dav-3510 pytest test/experimental -q`
  → **127 passed, 8 skipped**（8 条 skip 为 dWeight 只覆盖 FP32 的 dtype 参数）。
- 33 项功能检查全部通过（99% 元素准则，逐项 `ratio = 1.0000`）；本算子覆盖：
  `spline_basis_backward` 覆盖 `degree ∈ {1,2}` × `D ∈ {1,2,3}`。
- A2/A3（arch22）侧的 direct launch 入口尚未在真机执行，现状见 7.3。

### 7.3 arch22 复跑现状（2026-12-14）

可访问的 910B 实例是 ModelArts 单卡 910B4，CANN 8.0.0 + HDK 25.5.1，低于本仓库
要求的 CANN 9.1.0+（A2/A3 为 9.2.x）与 HDK 25.7.rc1+，无法完成构建：没有 `asc`
SDK（`find_package(ASC)` 找不到 `ASCConfig.cmake`）、bisheng 8.0.0 不认
`--asc-aicore-lang` / `--npu-arch=dav-2201`、头文件缺少 9.x 的 `InitSocState`、
`KERNEL_TASK_TYPE_DEFAULT` 与 `SetVectorMask` / `MaskMode`。因此 arch22 目前只有
交叉编译结论（`dav-2201` 内核对与 host 编译单元 0 error），运行时数据仍取 7.1 的
源库基线；环境到位后按第 6 节复跑即可换成 direct launch 实测值。

## 8. 已知风险

1. arch22（A2/A3）direct launch 入口尚未在真机执行；环境到位后按第 6 节复跑（见 7.3）。
2. 迁移版本未在本机（无 CANN/NPU 的 Windows 环境）编译；构建与功能验证需在 NPU
   环境按第 6 节执行。
3. H200 侧计时脚本与 910B 的 kernel 级计时口径不同，两张表之间不可直接相减比较。
