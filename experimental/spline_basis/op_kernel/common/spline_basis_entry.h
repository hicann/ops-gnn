/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Entry of the experimental ``spline_basis`` kernel, compiled by both architectures.
//
// The per-dtype ``__global__`` entries and the launch switch are identical for
// A2/A3 (dav-2201) and 950 (dav-3510): the element type is the only thing the
// entry dispatches on, and the kernel body it starts lives in
// ``spline_basis_kernel.h``, which carries the architecture differences itself.
// Keeping the entry here means the two architectures cannot drift apart, and
// each ``op_kernel/arch*`` unit only adds its ``__CCE_AICORE__`` guard.
#ifndef SPLINE_BASIS_ENTRY_H
#define SPLINE_BASIS_ENTRY_H

#include "spline_basis/op_kernel/common/spline_basis_kernel.h"
#include "spline_basis/op_kernel/common/spline_basis_launch.h"

namespace {

// One entry per element type keeps the dtype out of the device code. The
// KERNEL_TASK_TYPE is the same as the OPP form so the launch reserves the
// system/FFTS state the kernel was tuned with.
template <typename T>
__global__ __aicore__ void SplineBasisEntry(
                GM_ADDR pseudo,
                GM_ADDR kernel_size,
                GM_ADDR opened,
                GM_ADDR basis,
                GM_ADDR weight_index,
                SplineBasisTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    TPipe pipe;
    KernelSplineBasis<T> kernel(pipe);
    kernel.Init(pseudo, kernel_size, opened, basis, weight_index, tiling);
    kernel.Process();
}

}  // namespace

namespace opsgnn {

void LaunchSplineBasis(
    const void* pseudo,
    const int64_t* kernel_size,
    const uint8_t* opened,
    void* basis,
    int64_t* weight_index,
    const SplineBasisTilingData& tiling, uint32_t blocks,
    experimental::spline::SplineDType dtype, aclrtStream stream)
{
    GM_ADDR pseudoArg = (GM_ADDR)pseudo;
    GM_ADDR kernel_sizeArg = (GM_ADDR)kernel_size;
    GM_ADDR openedArg = (GM_ADDR)opened;
    GM_ADDR basisArg = (GM_ADDR)basis;
    GM_ADDR weight_indexArg = (GM_ADDR)weight_index;
    switch (dtype) {
    case experimental::spline::SplineDType::kFloat32:
        SplineBasisEntry<float><<<blocks, nullptr, stream>>>(
                pseudoArg,
                kernel_sizeArg,
                openedArg,
                basisArg,
                weight_indexArg, tiling);
        break;
    case experimental::spline::SplineDType::kFloat16:
        SplineBasisEntry<half><<<blocks, nullptr, stream>>>(
                pseudoArg,
                kernel_sizeArg,
                openedArg,
                basisArg,
                weight_indexArg, tiling);
        break;
    case experimental::spline::SplineDType::kBfloat16:
        SplineBasisEntry<bfloat16_t><<<blocks, nullptr, stream>>>(
                pseudoArg,
                kernel_sizeArg,
                openedArg,
                basisArg,
                weight_indexArg, tiling);
        break;
    default:
        break;
    }
}

}  // namespace opsgnn

#endif  // SPLINE_BASIS_ENTRY_H
