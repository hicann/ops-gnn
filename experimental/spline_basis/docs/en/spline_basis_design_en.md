<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# spline_basis design

## Semantics

`basis[e, s] = prod_d B_d(frac_d, k_mod_d)` and `weight_index[e, s]` is the
flattened weight row. `scale_d = kernel_size[d] - degree * opened[d]`,
`u_d = pseudo[e, d] * scale_d`, `k_mod_d = (s / (degree+1)**d) % (degree+1)`.

Interface: `ops_gnn.experimental.spline_basis`; see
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

The device tiles `tileRows` edges at a time: the pseudo row, the int64 knot
counts and the uint8 open flags are staged first, four polynomial columns are
evaluated per dimension and expanded to the support axis with `Gather`; the index
is accumulated in int32 and widened to int64. `degree=1/2/3`, `D<=12` and
`support<=4096` share one template; `D<=4 && support<=81` enables the column
reuse path (`tileRows<=512`), the general path derives `tileRows` from the UB
budget.

## Tiling

Tiling fields: `edges, dims, support, degree, rowsPerCore, tileRows`. The
grid is the AIV count clamped by `E`, `rowsPerCore = ceil(E / blockDim)`; the UB
budget is 3/4 of the reported capacity and both `RowBytes` and
`AlignedTileBytes` are checked so the real `InitBuffer` footprint fits.

## Precision

FP32 reads the inputs into float buffers directly; FP16/BF16 add low
precision input/output buffers and cast only at the UB boundary, so the
polynomial and the accumulation stay FP32 with a single RINT rounding.

## Architectures

`arch22` (A2/A3, dav-2201) and `arch35` (950, dav-3510) share
`op_kernel/common/spline_basis_kernel.h`; each directory only provides the three dtype
entries and the launch, and the kernel body distinguishes the 950 register vector
path with `__NPU_ARCH__ == 3510`. The host tiling is architecture independent and
queries the UB capacity and AIV count through `PlatformAscendCManager`.

## Tests

`test/experimental/spline_basis/{arch22,arch35}/`: the weight index is
compared exactly and the basis values against a float64 CPU reference under the
99% mixed-tolerance rule; degree 1-3, D=1..4, empty edges, non-contiguous inputs
and invalid dtype/degree/dimension are covered.

```bash
NPU_DEVICE_ID=0 python -m pytest test/experimental/spline_basis/ -q
NPU_DEVICE_ID=0 python test/experimental/spline_basis/arch22/benchmark_spline_basis.py --iter 50
```
