/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host side of the experimental ``spline_basis_backward`` operator.
//
// grad_pseudo[e, d] = -scale_d * sum_s grad_basis[e, s] * dB/du(frac_d, k_mod_d)
// (+ the term of the second knot when frac_d == 1), with the same per-dimension
// k_mod split and polynomial derivative as the reference. Shapes follow the
// forward operator; the kernel computes in FP32 and casts at the UB boundary.
//
// The tiling is shared with ``spline_basis`` through
// common/spline_basis_tiling.h: both operators walk the same edge list, so the
// only thing that differs is the UB footprint of one edge.

#include "spline_basis_backward/op_host/spline_basis_backward.h"

#include <cstdint>

#include "spline_basis_backward/op_host/spline_basis_backward_tiling.h"
#include "spline_basis_backward/op_kernel/common/spline_basis_backward_launch.h"

#include "common/spline_basis_tiling.h"
#include "common/spline_common.h"

#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

using at::Tensor;
namespace detail = experimental::spline;

bool ComputePlan(int64_t edges, int64_t dims, int64_t degree,
                 experimental::spline::SplineDType dtype,
                 SplineBasisBackwardTilingData* tiling, uint32_t* blocks)
{
    return detail::PlanBasis(edges, dims, degree, dtype, true, tiling, blocks);
}

}  // namespace

torch::Tensor SplineBasisBackward(const torch::Tensor& grad_basis, const torch::Tensor& pseudo,
                                  const torch::Tensor& kernel_size, const torch::Tensor& opened,
                                  int64_t degree)
{
    detail::CheckTensor(grad_basis, "spline_basis_backward: grad_basis");
    detail::CheckTensor(pseudo, "spline_basis_backward: pseudo");
    detail::CheckTensor(kernel_size, "spline_basis_backward: kernel_size");
    detail::CheckTensor(opened, "spline_basis_backward: opened");
    TORCH_CHECK(pseudo.dim() == 2 && grad_basis.dim() == 2,
                "spline_basis_backward expects grad_basis[E, S] and pseudo[E, D]");
    TORCH_CHECK(grad_basis.scalar_type() == pseudo.scalar_type() &&
                    grad_basis.device() == pseudo.device(),
                "spline_basis_backward: grad_basis must match pseudo dtype and device");
    const auto dtype = detail::DtypeOf(pseudo, "spline_basis_backward: pseudo");
    TORCH_CHECK(kernel_size.scalar_type() == at::kLong && opened.scalar_type() == at::kByte,
                "spline_basis_backward: kernel_size must be int64 and opened must be uint8");
    TORCH_CHECK(kernel_size.device() == pseudo.device() && opened.device() == pseudo.device(),
                "spline_basis_backward inputs must share one NPU device");
    TORCH_CHECK(degree >= 1 && degree <= 3, "spline_basis_backward: degree must be 1, 2 or 3");

    const int64_t edges = pseudo.size(0);
    const int64_t dims = pseudo.size(1);
    TORCH_CHECK(dims >= 1 && dims <= detail::kMaxDims && kernel_size.numel() == dims &&
                    opened.numel() == dims,
                "spline_basis_backward inputs must agree on D, with 1 <= D <= 12");
    const int64_t support = detail::ComputeSupport(degree, dims);
    TORCH_CHECK(support > 0, "spline_basis_backward: support (degree + 1) ** D exceeds 4096");
    TORCH_CHECK(grad_basis.size(0) == edges && grad_basis.size(1) == support,
                "spline_basis_backward: grad_basis must have shape [E, (degree+1)**D]");

    c10_npu::OptionalNPUGuard device_guard(pseudo.device());
    const Tensor grad_contiguous = grad_basis.contiguous();
    const Tensor pseudo_contiguous = pseudo.contiguous();
    const Tensor kernel_size_contiguous = kernel_size.contiguous();
    const Tensor opened_contiguous = opened.contiguous();

    // The kernel writes a contiguous [E, D] buffer; a strided pseudo would
    // otherwise hand back a view that misreads those bytes.
    auto grad_pseudo = at::empty({edges, dims}, pseudo.options());
    if (edges == 0) {
        return grad_pseudo;
    }

    SplineBasisBackwardTilingData tiling{};
    uint32_t blocks = 1;
    TORCH_CHECK(ComputePlan(edges, dims, degree, dtype, &tiling, &blocks),
                "spline_basis_backward: the requested shape does not fit the device UB budget");

    const auto stream = c10_npu::getCurrentNPUStream(pseudo.device().index());
    LaunchSplineBasisBackward(grad_contiguous.data_ptr(), pseudo_contiguous.data_ptr(),
                              kernel_size_contiguous.data_ptr<int64_t>(),
                              opened_contiguous.data_ptr<uint8_t>(), grad_pseudo.data_ptr(), tiling,
                              blocks, dtype, stream);
    return grad_pseudo;
}

}  // namespace opsgnn
