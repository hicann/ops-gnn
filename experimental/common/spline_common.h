/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

// Shared host-side contract of the spline operator family: element type
// mapping, the "NPU strided floating point tensor" gate every input passes, and
// the device byte size. The kernels are identical for the three floating point
// types, so every host translates the dtype once and hands the launch entry a
// SplineDType.

#include <cstdint>
#include <vector>

#include "common/spline_dtype.h"

#include "torch/extension.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"

namespace opsgnn {
namespace experimental {
namespace spline {

// The three supported element types, mapped from the tensor. An unsupported
// type fails here instead of reaching a kernel that would reinterpret bytes.
inline SplineDType DtypeOf(const at::Tensor& value, const char* name)
{
    if (value.scalar_type() == at::kFloat) {
        return SplineDType::kFloat32;
    }
    if (value.scalar_type() == at::kHalf) {
        return SplineDType::kFloat16;
    }
    if (value.scalar_type() == at::kBFloat16) {
        return SplineDType::kBfloat16;
    }
    TORCH_CHECK(false, name, " must be float32, float16 or bfloat16");
    return SplineDType::kFloat32;
}

inline uint64_t ElementBytes(SplineDType dtype)
{
    return dtype == SplineDType::kFloat32 ? 4u : 2u;
}

// Every spline input is an NPU tensor of the strided layout. The kernels index
// raw rows, so a non-contiguous view is rejected rather than silently copied:
// the caller sees the same storage it passed in and owns the contiguous copy.
inline void CheckTensor(const at::Tensor& value, const char* name)
{
    TORCH_CHECK(value.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
    TORCH_CHECK(value.layout() == at::kStrided, name, " must be a strided tensor");
}

// The whole family uses one floating point type for its feature inputs and
// keeps the weight index in int64. Mixed types would need a kernel variant the
// tiling does not budget for, so they fail before any allocation.
inline SplineDType CheckFloatInputs(const std::vector<at::Tensor>& values,
                                    const std::vector<const char*>& names)
{
    TORCH_CHECK(values.size() == names.size(), "spline: mismatched dtype check list");
    for (size_t i = 0; i < values.size(); ++i) {
        CheckTensor(values[i], names[i]);
        if (i == 0) {
            continue;
        }
        TORCH_CHECK(values[i].scalar_type() == values[0].scalar_type(),
                    names[i], " must share the dtype of ", names[0]);
        TORCH_CHECK(values[i].device() == values[0].device(),
                    names[i], " must live on the same NPU as ", names[0]);
    }
    return DtypeOf(values[0], names[0]);
}

inline void CheckIndex(const at::Tensor& index, const char* name)
{
    CheckTensor(index, name);
    TORCH_CHECK(index.scalar_type() == at::kLong, name, " dtype must be int64");
}

// weight_index is the one int64 input of the four weighting operators and they
// all require the same [E, S] shape on the same device as the features. The
// support count itself is whatever the caller passes; it is not derived here.
inline void CheckWeightIndexShape(const at::Tensor& index, const at::Tensor& features, int64_t edges,
                                  int64_t support, const char* name)
{
    TORCH_CHECK(index.dim() == 2 && index.size(0) == edges && index.size(1) == support, name,
                ": weight_index must be int64 [E, S]");
    TORCH_CHECK(index.device() == features.device(),
                name, ": weight_index must live on the same NPU");
}

// The kernels index raw rows, so every input is made contiguous first. Returning
// the tensors keeps the storage alive for the whole launch.
inline std::vector<at::Tensor> AsContiguous(const std::vector<at::Tensor>& values)
{
    std::vector<at::Tensor> out;
    out.reserve(values.size());
    for (const auto& value : values) {
        out.push_back(value.contiguous());
    }
    return out;
}

}  // namespace spline
}  // namespace experimental
}  // namespace opsgnn
