<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# spline_basis_backward design

## Semantics

`grad_pseudo[e, d] = scale_d * sum_s grad_basis[e, s] * dB/du(frac_d, k_mod_d) * prod_{j!=d} B_j(frac_j, k_mod_j)`.

Interface: `ops_gnn.experimental.spline_basis_backward`; see
[api_reference](../../../../docs/en/api_reference.md#experimental-operators).

## Shapes and constraints

Floating point inputs and outputs share one dtype (FP32 / FP16 / BF16) and one
NPU device; index tensors are int64. Every tensor must be a strided NPU tensor;
non-contiguous inputs are copied by the wrapper. A mismatched dtype, shape or
dimension is rejected on the host with `TORCH_CHECK`; there is no silent
fallback. `E == 0` follows the operator contract (basis/weighting return empty
outputs; `weighting_backward_weight` still launches to zero-fill its non-empty
output).

## Device implementation

Each tile stages the grad_basis row and the pseudo row and broadcasts per
dimension: the derivative/forward polynomial of the current dimension is
multiplied by the forward values of the other dimensions and reduced over the
support axis. The `D<=4` path packs the per-support factors into a transposed
buffer to avoid repeated gathers.

## Tiling

The fields match basis with a `tileRows` cap of 128 on the fast path;
`grad_basis` must be `[E, S]` with S derived from degree and D, which the host
validates before tiling.

## Precision

Same as basis: low precision changes only the UB boundary and the
derivative runs in FP32.

## Architectures

`arch22` (A2/A3, dav-2201) and `arch35` (950, dav-3510) share
`op_kernel/common/spline_basis_backward_kernel.h`; each directory only provides the three dtype
entries and the launch, and the kernel body distinguishes the 950 register vector
path with `__NPU_ARCH__ == 3510`. The host tiling is architecture independent and
queries the UB capacity and AIV count through `PlatformAscendCManager`.

## Tests

Same directory layout as basis; the explicit backward is additionally
cross-checked against the autograd gradient of the float64 forward.

```bash
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis_backward/ -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis_backward/arch22/benchmark_spline_basis_backward.py --iter 50
```
