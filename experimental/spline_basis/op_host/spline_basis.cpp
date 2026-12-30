/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host side of the experimental ``spline_basis`` operator.
//
// Semantics match torch_spline_conv/csrc/basis.cpp and the CPU reference:
//   scale_d    = kernel_size[d] - degree * opened[d]
//   u          = pseudo[e, d] * scale_d
//   basis[e,s] = prod_d B(frac_d, k_mod_d)
//   index[e,s] = sum_d ((floor(u_d) + k_mod_d) mod kernel_size[d]) * stride_d
// with k_mod_d = (s / (degree+1)**d) % (degree+1). The device kernel does all
// arithmetic; the host only validates, tiles and launches.
//
// Registered combinations: (pseudo, basis) = (FP32, FP32) / (FP16, FP16) /
// (BF16, BF16); weight_index is int64 in every combination. The device kernel
// always computes in FP32 and only casts at the UB boundary.
//
// The tiling is shared with ``spline_basis_backward`` through
// common/spline_basis_tiling.h: both operators walk the same edge list, so the
// only thing that differs is the UB footprint of one edge.

#include "spline_basis/op_host/spline_basis.h"

#include <cstdint>
#include <cstdlib>
#include <string>

#include "spline_basis/op_host/spline_basis_tiling.h"
#include "spline_basis/op_kernel/common/spline_basis_launch.h"

#include "common/spline_basis_tiling.h"
#include "common/spline_common.h"

#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {
namespace {

using at::Tensor;
namespace detail = experimental::spline;

// Opt-in value validation, matching the source project: it synchronizes with
// the host and is never part of the numerical path.
void CheckValues(const Tensor& pseudo, const Tensor& kernel_size, const Tensor& opened, int64_t degree)
{
    const char* strict = std::getenv("SPLINE_NPU_VALIDATE_VALUES");
    if (strict == nullptr || std::string(strict) != "1") {
        return;
    }
    const auto flags = opened.to(at::kLong);
    const bool valid = (kernel_size > 0).all().item<bool>() &&
                       (kernel_size > degree * flags).all().item<bool>() &&
                       (opened <= 1).all().item<bool>() && at::isfinite(pseudo).all().item<bool>() &&
                       (pseudo >= 0).all().item<bool>() && (pseudo <= 1).all().item<bool>();
    TORCH_CHECK(valid, "spline_basis: invalid knot count/open flag or pseudo outside finite [0, 1]");
}

bool ComputePlan(int64_t edges, int64_t dims, int64_t degree,
                 experimental::spline::SplineDType dtype, SplineBasisTilingData* tiling,
                 uint32_t* blocks)
{
    return detail::PlanBasis(edges, dims, degree, dtype, false, tiling, blocks);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> SplineBasis(const torch::Tensor& pseudo,
                                                    const torch::Tensor& kernel_size,
                                                    const torch::Tensor& opened, int64_t degree)
{
    detail::CheckTensor(pseudo, "spline_basis: pseudo");
    detail::CheckTensor(kernel_size, "spline_basis: kernel_size");
    detail::CheckTensor(opened, "spline_basis: opened");
    TORCH_CHECK(pseudo.dim() == 2 && kernel_size.dim() == 1 && opened.dim() == 1,
                "spline_basis expects pseudo[E, D], kernel_size[D], opened[D]");
    const auto dtype = detail::DtypeOf(pseudo, "spline_basis: pseudo");
    TORCH_CHECK(kernel_size.scalar_type() == at::kLong && opened.scalar_type() == at::kByte,
                "spline_basis: kernel_size must be int64 and opened must be uint8");
    TORCH_CHECK(kernel_size.device() == pseudo.device() && opened.device() == pseudo.device(),
                "spline_basis inputs must share one NPU device");
    TORCH_CHECK(degree >= 1 && degree <= 3, "spline_basis: degree must be 1, 2 or 3");

    const int64_t dims = pseudo.size(1);
    TORCH_CHECK(dims >= 1 && dims <= detail::kMaxDims && kernel_size.numel() == dims &&
                    opened.numel() == dims,
                "spline_basis inputs must agree on D, with 1 <= D <= 12");
    const int64_t support = detail::ComputeSupport(degree, dims);
    TORCH_CHECK(support > 0, "spline_basis: support (degree + 1) ** D exceeds 4096");

    c10_npu::OptionalNPUGuard device_guard(pseudo.device());
    const Tensor pseudo_contiguous = pseudo.contiguous();
    const Tensor kernel_size_contiguous = kernel_size.contiguous();
    const Tensor opened_contiguous = opened.contiguous();
    CheckValues(pseudo_contiguous, kernel_size_contiguous, opened_contiguous, degree);

    auto basis = at::empty({pseudo.size(0), support}, pseudo.options());
    auto index = at::empty({pseudo.size(0), support}, pseudo.options().dtype(at::kLong));
    if (pseudo.size(0) == 0) {
        return {basis, index};
    }

    SplineBasisTilingData tiling{};
    uint32_t blocks = 1;
    TORCH_CHECK(ComputePlan(pseudo.size(0), dims, degree, dtype, &tiling, &blocks),
                "spline_basis: the requested shape does not fit the device UB budget");

    const auto stream = c10_npu::getCurrentNPUStream(pseudo.device().index());
    LaunchSplineBasis(pseudo_contiguous.data_ptr(), kernel_size_contiguous.data_ptr<int64_t>(),
                opened_contiguous.data_ptr<uint8_t>(), basis.data_ptr(),
                index.data_ptr<int64_t>(), tiling, blocks, dtype, stream);
    return {basis, index};
}

}  // namespace opsgnn
