<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# `spline_basis_backward` test report (experimental)

This report records the correctness and performance baseline of the experimental
operator `spline_basis_backward` (gradient of the spline basis with respect to pseudo) for arch22 (A2/A3, dav-2201) and arch35 (950,
dav-3510). The numbers are taken from the six-operator run of the source project
`pytorch_spline_conv_npu`, split per operator. Kernels and tiling arithmetic
moved to `ops_gnn.experimental` unchanged; re-measurement commands for this
repository are listed in section 6.

## 1. Scope

| Item | Value |
|---|---|
| Operator | `spline_basis_backward` (gradient of the spline basis with respect to pseudo) |
| Architectures | arch22: A2/A3 (dav-2201); arch35: 950 (dav-3510) |
| Dtypes | FP32 / FP16 / BF16; the index is always int64 |
| Scenarios | this operator is part of the 268-per-dtype, 804-total family suite |
| Extra cases | 211 family cases (this operator: basis 82 cases) |

## 2. Correctness

- 804/804 family scenarios pass (268 x 3 dtypes), including this operator. The
  reference is a float64 CPU computation on the same inputs; `weight_index` is
  compared exactly and floats follow the CANN mixed tolerance standard with 99%
  of elements inside the limit (FP32 `atol=2^-13, rtol=1e-2`, FP16 `2^-10, 0.1`,
  BF16 `2^-7, 0.1`).
- All 211 family extra cases pass (basis 82 cases relate to this operator),
  covering large support, narrow and wide channels, repeated indices, empty
  inputs and boundary knots.
- Integration: 19 upstream CPU tests, 21 native NPU API/autograd tests and 3 PyG
  model tests pass; 59 API tests pass; the host tiling check passes 1461/1461;
  Triton was never loaded.
- 950 (Ascend950PR_957b, CANN 9.2.0, torch 2.9.0+cpu, torch-npu 2.9.0.post7)
  builds and installs the six-operator OPP and wheel in isolation; the same 804
  scenarios and 59 API tests pass. That round only established usability and did
  not measure 950 against H200. PyG integration ran only on 910B.
- Provenance: the 804 scenarios and 211 extra cases were produced on 910B1 over
  the source OPP path (7.1); 950 additionally ran the repository suite over the
  direct-launch path (7.2), so the two rounds complement each other.

## 3. Performance

Speedup = H200 latency / Ascend latency; above 1 means faster than H200.

### 3.1 910B (Ascend910B1, CANN 9.0, FP32, source `3038bb2`)

| Operator | >=0.1x H200 | Range | Geomean |
|---|---:|---:|---:|
| basis backward | 6/6 | 0.548–1.686× | 1.098× |

Across the family 44/44 cases reach 0.1x and 22/44 reach 0.4x. Timing is
`msprof op --aic-metrics=BasicInfo --launch-count=121 --warm-up=20`: mean Task
Duration of the 100 launches after the 21st, kernel level, without public API
host overhead.

### 3.2 950 (Ascend950PR, CANN 9.2.0, FP32, source `0a32e7d`)

Target 0.2x H200; three complete runs take the slowest value per case.

| Operator | >=0.2x H200 | Range | Geomean |
|---|---:|---:|---:|
| basis backward | 7/7 | 0.410–1.481× | 0.796× |

Across the family 50/50 pass; the tightest case is 0.20283x (about 1.40% latency
margin). Timing uses the supplied 50-line script: 20 warm-ups, 100 calls,
`perf_counter` with boundary synchronization, i.e. end-to-end wall clock that
includes host overhead.

## 4. Optimisation highlights

- `spline_basis_backward`: shares the fraction expansion and knot tables of the basis family; the backward reuses the same column layout.

## 5. Changes made by this integration

| Item | Source project | This repository |
|---|---|---|
| Form | ACLNN + one OPP package | `ops_gnn.experimental`, direct launch |
| Entry | generated ACLNN wrapper + `GET_TILING_DATA` | three dtype `<<<>>>` entries, tiling passed by value |
| Tiling | `gert::TilingContext` + `platform_ascendc::PlatformAscendC` | `at::Tensor` metadata + `PlatformAscendCManager` |
| Workspace | allocated by OPP (with SDK reserve) | only on the dWeight partial-table path, reserve first |
| Kernel | Ascend C kernel | kept verbatim, shared by arch22/arch35 under `op_kernel/common` |

The kernel body and tiling arithmetic are preserved, so the tables describe the
expected performance of the port. Actual numbers must be re-measured on target
hardware with section 6 and recorded.

## 6. Reproduce

```bash
# arch22 (A2/A3)
NPU_ARCH=dav-2201 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis_backward/arch22/benchmark_spline_basis_backward.py --iter 50

# arch35 (950)
NPU_ARCH=dav-3510 MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis_backward/arch35/benchmark_spline_basis_backward.py --iter 50

# Optional host value validation (adds a synchronization, not used for timing)
SPLINE_NPU_VALIDATE_VALUES=1 NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward -q
```

## 7. Device runs

### 7.1 A2/A3 (910B1), source-project OPP run (2026-10-12)

Ascend910B1, CANN 9.0, torch 2.9.0+cpu, torch-npu 2.9.0.post2, pinned source
`3038bb2`, FP32/FP16/BF16. This round ran in the source project over OPP/ACLNN,
not through the direct-launch entry of this repository, and travels with the
code as the baseline for the arch22 kernels and tiling. Raw data lives in the
source project as `performance/h200-910b-20261012.json` and
`performance/correctness-910b-20261012.json`:

- Correctness: 268/268 per dtype, 804 scenarios in total; the extra basis 82,
  weighting 94 and dWeight 35 cases pass; upstream CPU 19, native NPU 21 and PyG
  3 pass; Triton was not loaded.
- Performance: family-wise 44/44 rows reach 0.1x H200 and 22/44 reach 0.4x; this
  operator's geomean is in section 3.1.
- The round covers the source project's `ascend910b` OPP registration. After the
  port replaced the entry layer with direct launch, the arch22 entry still has to
  be re-run on 910B with section 6; the current status is in 7.3.

### 7.2 950 (2026-12-14)

Ascend950DT (dav-3510), CANN 9.1.0, torch 2.7.1 + torch_npu 2.7.1.post4, bisheng
15.0.5. Five pre-existing kernels of this repository do not compile against this
CANN version, so the operators of this batch were built on their own: arch35
kernels with the same `bisheng --asc-aicore-lang --npu-arch=dav-3510` flags the
repository uses, host units with the `_pybind` g++ flags, linked into a minimal
pybind module for the comparison.

- This operator's arch35 kernel and host unit compile with 0 errors; only the
  `(GM_ADDR)` `-Wignored-attributes` warnings remain, as in the repository's own
  kernels.
- The repository suite runs against a stub `ops_gnn` package:
  `NPU_ARCH=dav-3510 pytest test/experimental -q` -> **127 passed, 8 skipped**
  (the skips are the FP32-only dWeight dtype entries).
- All 33 functional checks pass (99% element rule, `ratio = 1.0000` for every
  one); for this operator: `spline_basis_backward` over `degree ∈ {1,2}` × `D ∈ {1,2,3}`.
- The direct-launch arch22 entry has not run on a device yet; see 7.3.

### 7.3 arch22 re-run status (2026-12-14)

The reachable 910B instance is a single-card ModelArts 910B4, CANN 8.0.0 with
HDK 25.5.1, below the CANN 9.1.0+ (9.2.x for A2/A3) and HDK 25.7.rc1+ this
repository requires: no `asc` SDK (`find_package(ASC)` finds no `ASCConfig.cmake`),
bisheng 8.0.0 rejects `--asc-aicore-lang` and `--npu-arch=dav-2201`, and the
headers lack `AscendC::InitSocState`, `KERNEL_TASK_TYPE_DEFAULT` and the
`SetVectorMask` / `MaskMode` interface. arch22 therefore only has a cross-compile
result so far (the `dav-2201` kernel and host unit compile with 0 errors), and
runtime numbers stay on the source baseline of 7.1; once a matching environment
is available, section 6 replaces them with direct-launch measurements.

## 8. Known risks

1. the arch22 (A2/A3) direct-launch entry has not run on a device yet; re-run with section 6 once a matching environment is available (see 7.3).
2. The port was not compiled in the authoring environment (Windows, no CANN/NPU);
   build and functional verification must run on an NPU host using section 6.
3. The H200 timing script and the kernel-level 910B timer use different scopes, so
   the two tables are not directly comparable.
