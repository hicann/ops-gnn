/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host-side tiling primitives shared by the six spline operators.
//
// Every operator answers the same three questions before it launches: how much
// UB the element type needs, how many blocks the kernel may use, and how many
// bytes of that budget the tile search may spend. The answers are the same for
// all of them, so they live here once; an operator keeps only the arithmetic
// that describes its own buffers (``RowBytes``/``AlignedTileBytes``) and the
// fill of its own tiling structure.
#ifndef OPSGNN_EXPERIMENTAL_COMMON_SPLINE_TILING_H
#define OPSGNN_EXPERIMENTAL_COMMON_SPLINE_TILING_H

#include <algorithm>
#include <cstdint>
#include <limits>

#include "common/spline_dtype.h"

#include "tiling/platform/platform_ascendc.h"

namespace opsgnn {
namespace experimental {
namespace spline {

// Contract limits of the whole family: at most 12 dimensions and 4096 support
// points, which is what the kernels size their workspace for.
constexpr int64_t kMaxDims = 12;
constexpr int64_t kMaxSupport = 4096;

constexpr uint64_t kFloatBytes = 4u;
constexpr uint64_t kIndexBytes = 8u;

// 32B is the granularity TPipe::InitBuffer rounds every allocation up to.
inline uint64_t AlignUp32(uint64_t value)
{
    return (value + 31u) / 32u * 32u;
}

// UB shape implied by the element type. FP32 keeps one buffer per role (the
// validated layout); FP16/BF16 add a low precision input buffer and an output
// buffer, so the tiling has to reserve for both.
struct UbShape {
    bool staging = false;
    uint64_t lowp_bytes = kFloatBytes;
};

inline UbShape UbShapeOf(SplineDType dtype)
{
    UbShape shape;
    shape.staging = dtype != SplineDType::kFloat32;
    shape.lowp_bytes = shape.staging ? 2u : kFloatBytes;
    return shape;
}

// (degree + 1) ** dims, or -1 when outside the supported range.
inline int64_t ComputeSupport(int64_t degree, int64_t dims)
{
    if (degree < 1 || degree > 3 || dims < 1 || dims > kMaxDims) {
        return -1;
    }
    int64_t support = 1;
    for (int64_t d = 0; d < dims; ++d) {
        support *= (degree + 1);
        if (support > kMaxSupport) {
            return -1;
        }
    }
    return support;
}

// The five shape numbers every spline operator tiles with. ``edges`` may be
// zero (an empty edge list still has a legal grid); the rest start at one.
struct Dims {
    int64_t edges = 0;
    int64_t inputs = 0;
    int64_t outputs = 0;
    int64_t support = 0;
    int64_t kernel_size = 0;
};

// The tiling structures store every dimension as uint32, so a shape that does
// not fit one would be truncated into a different problem. Reject it here.
inline bool DimsFitU32(const Dims& dims)
{
    const uint64_t limit = std::numeric_limits<uint32_t>::max();
    return dims.edges >= 0 && dims.inputs >= 1 && dims.outputs >= 1 && dims.support >= 1 &&
           dims.kernel_size >= 1 && static_cast<uint64_t>(dims.edges) <= limit &&
           static_cast<uint64_t>(dims.inputs) <= limit &&
           static_cast<uint64_t>(dims.outputs) <= limit &&
           static_cast<uint64_t>(dims.support) <= limit &&
           static_cast<uint64_t>(dims.kernel_size) <= limit;
}

// Copy the shape into an operator's tiling structure. Every spline tiling
// structure starts with these five fields, so one template serves them all.
template <typename Tiling>
inline void FillDims(const Dims& dims, Tiling* tiling)
{
    tiling->edges = static_cast<uint32_t>(dims.edges);
    tiling->inputs = static_cast<uint32_t>(dims.inputs);
    tiling->outputs = static_cast<uint32_t>(dims.outputs);
    tiling->support = static_cast<uint32_t>(dims.support);
    tiling->kernelSize = static_cast<uint32_t>(dims.kernel_size);
}

// Grid the caller launches with, plus the UB budget its tile search may use.
struct LaunchShape {
    uint32_t block_dim = 1;
    uint32_t rows_per_core = 0;
    uint64_t budget = 0;
};

// Three quarters of the device UB. Returns false instead of guessing: a
// hard-coded figure would silently mis-tile the kernel.
inline bool UbBudget(uint64_t* budget)
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (platform == nullptr) {
        return false;
    }
    uint64_t ub_size = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    if (ub_size == 0) {
        return false;
    }
    *budget = ub_size * 3u / 4u;
    return true;
}

// Queried UB capacity in bytes, or zero when the platform cannot report it.
// The callers turn the zero into a TORCH_CHECK naming their own operator.
inline uint64_t UbCapacity()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (platform == nullptr) {
        return 0u;
    }
    uint64_t ub_size = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    return ub_size;
}

// Bytes the framework reserves ahead of a workspace allocation. Only the
// operators that own a workspace need it.
inline uint64_t SystemWorkspaceBytes()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    return platform == nullptr ? 0u : platform->GetLibApiWorkSpaceSize();
}

// Number of vector cores the grid may target, or zero when the platform cannot
// report one. No silent fallback: without a real core count the grid is a guess.
inline uint32_t CoreNum()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (platform == nullptr) {
        return 0u;
    }
    uint32_t vector_cores = platform->GetCoreNumAiv();
    if (vector_cores == 0) {
        vector_cores = platform->GetCoreNumVector();
    }
    return vector_cores;
}

// One block per vector core, capped by the number of rows, plus the UB budget
// the operator's tile search has to fit into. An empty row list still gets a
// single block: the device exits on E == 0, but the grid has to be legal.
inline bool ComputeLaunchShape(int64_t rows, LaunchShape* shape)
{
    const uint32_t vector_cores = CoreNum();
    if (vector_cores == 0) {
        return false;
    }

    uint32_t block_dim = 1;
    if (rows > 0) {
        const int64_t wanted = std::min<int64_t>(rows, static_cast<int64_t>(vector_cores));
        block_dim = static_cast<uint32_t>(std::max<int64_t>(wanted, 1));
    }
    uint64_t budget = 0;
    if (!UbBudget(&budget)) {
        return false;
    }
    shape->block_dim = block_dim;
    shape->rows_per_core = static_cast<uint32_t>((rows + block_dim - 1) / block_dim);
    shape->budget = budget;
    return true;
}

// Shape fields every weighting tiling structure starts with, plus the per-core
// row count and the grid the caller launches with. The per-path window plans are
// filled by each operator afterwards.
template <typename Tiling>
inline void FillCommonTiling(const Dims& dims, const LaunchShape& launch, uint32_t* blocks,
                             Tiling* tiling)
{
    FillDims(dims, tiling);
    tiling->rowsPerCore = launch.rows_per_core;
    *blocks = launch.block_dim;
}

// The two weighted-gradient hosts both carry a cached-window plan. Zero it
// before the search so a rejected window keeps the general path.
template <typename Tiling>
inline void ResetCachedPlan(Tiling* tiling)
{
    tiling->cachedInputs = 0u;
    tiling->cachedRows = 0u;
}

// Prologue shared by the three weighting hosts: the five shape numbers, the
// grid the caller launches with, and the UB envelope the tile search spends.
// Each host then keeps only the arithmetic that describes its own buffers.
struct WeightingPlan {
    Dims dims;
    LaunchShape launch;
    UbShape shape;
};

inline bool ResolveWeightingPlan(int64_t edges, int64_t inputs, int64_t outputs, int64_t support,
                                 int64_t kernel_size, SplineDType dtype, WeightingPlan* plan)
{
    plan->dims = Dims{edges, inputs, outputs, support, kernel_size};
    if (!DimsFitU32(plan->dims)) {
        return false;
    }
    if (!ComputeLaunchShape(edges, &plan->launch)) {
        return false;
    }
    plan->shape = UbShapeOf(dtype);
    return true;
}

}  // namespace spline
}  // namespace experimental
}  // namespace opsgnn

#endif  // OPSGNN_EXPERIMENTAL_COMMON_SPLINE_TILING_H
