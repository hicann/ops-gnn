/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Tiling of the basis family: ``spline_basis`` and ``spline_basis_backward``.
//
// Both operators walk the same ``[E, D]`` edge list and tile it the same way;
// only the UB footprint of one edge differs, because the forward writes a
// support-wide basis plus an int64 index while the gradient keeps per-dimension
// accumulators. The two footprints live here next to the shared plan, so the
// two host files only describe their own contract and call ``PlanBasis``.
#ifndef OPSGNN_EXPERIMENTAL_COMMON_SPLINE_BASIS_TILING_H
#define OPSGNN_EXPERIMENTAL_COMMON_SPLINE_BASIS_TILING_H

#include <algorithm>
#include <cstdint>
#include <limits>

#include "common/spline_dtype.h"
#include "common/spline_tiling.h"

namespace opsgnn {
namespace experimental {
namespace spline {

// UB bytes one edge needs for the forward: pseudo + basis + int64 index, and,
// for the low precision combinations, the low precision pseudo input, the float
// pseudo staging, the float basis staging and the low precision basis output.
inline uint64_t ForwardRowBytes(const UbShape& shape, int64_t dims, int64_t support)
{
    const uint64_t d = static_cast<uint64_t>(dims);
    const uint64_t s = static_cast<uint64_t>(support);
    if (!shape.staging) {
        if (dims <= 4 && support <= 81) {
            // Four polynomial columns/dimension plus 16 per-edge vector scratch
            // columns. The aligned calculation below includes compare masks.
            return 36u * d + 64u + (20u + 4u * d) * s;
        }
        return 4u * d + 12u * s;
    }
    return (shape.lowp_bytes + 4u) * d + (4u + shape.lowp_bytes + 8u) * s;
}

// The same figure after the 32B rounding TPipe::InitBuffer applies, plus the
// small per-kernel parameter buffers.
inline uint64_t ForwardAlignedBytes(const UbShape& shape, uint64_t tile, int64_t dims, int64_t support)
{
    const uint64_t d = static_cast<uint64_t>(dims);
    const uint64_t s = static_cast<uint64_t>(support);
    if (!shape.staging) {
        if (dims <= 4 && support <= 81) {
            const uint64_t column_bytes = AlignUp32(tile * 4u);
            return AlignUp32(tile * d * 4u) + AlignUp32(tile * s * 4u) +
                   AlignUp32(tile * s * 8u) + 8u * d * column_bytes +
                   (d + 2u) * AlignUp32(tile * s * 4u) + 16u * column_bytes +
                   AlignUp32((tile + 7u) / 8u);
        }
        return AlignUp32(tile * d * 4u) + AlignUp32(tile * s * 4u) +
               AlignUp32(tile * s * 8u);
    }
    return AlignUp32(tile * d * shape.lowp_bytes) + AlignUp32(tile * d * 4u) +
           AlignUp32(tile * s * 4u) + AlignUp32(tile * s * shape.lowp_bytes) +
           AlignUp32(tile * s * 8u);
}

// UB bytes one edge needs for the gradient: grad_basis + pseudo + grad_pseudo,
// and, with staging, the low precision grad_basis and pseudo inputs plus their
// float staging, and the float grad_pseudo staging plus its low output.
inline uint64_t GradRowBytes(const UbShape& shape, int64_t dims, int64_t support)
{
    const uint64_t d = static_cast<uint64_t>(dims);
    const uint64_t s = static_cast<uint64_t>(support);
    if (!shape.staging) {
        if (dims <= 4 && support <= 81) {
            // Packed inputs/output/transpose offsets plus forward and backward
            // (4 digits/dim), per-dimension accumulator columns, scratch.
            return 4u * s + 48u * d + 48u;
        }
        return 8u * d + 4u * s;
    }
    return (2u * shape.lowp_bytes + 8u) * d + (shape.lowp_bytes + 4u) * s;
}

inline uint64_t GradAlignedBytes(const UbShape& shape, uint64_t tile, int64_t dims, int64_t support)
{
    const uint64_t d = static_cast<uint64_t>(dims);
    const uint64_t s = static_cast<uint64_t>(support);
    if (!shape.staging) {
        if (dims <= 4 && support <= 81) {
            return AlignUp32(tile * s * 4u) + 3u * AlignUp32(tile * d * 4u) +
                   (9u * d + 12u) * AlignUp32(tile * 4u);
        }
        return AlignUp32(tile * s * 4u) + AlignUp32(tile * d * 4u) + AlignUp32(tile * d * 4u);
    }
    return AlignUp32(tile * s * shape.lowp_bytes) + AlignUp32(tile * s * 4u) +
           AlignUp32(tile * d * shape.lowp_bytes) + AlignUp32(tile * d * 4u) +
           AlignUp32(tile * d * 4u) + AlignUp32(tile * d * shape.lowp_bytes);
}

// The knot indices the kernel reads are per dimension, in int64 plus uint8.
inline uint64_t ParameterBytes(int64_t dims)
{
    const uint64_t d = static_cast<uint64_t>(dims);
    return AlignUp32(d * kIndexBytes) + AlignUp32(d);
}

// Low-support shapes fit several hundred edges; a larger tile amortizes the
// per-tile setup, and the aligned check below is final. The gradient caps
// lower because its per-edge footprint is wider.
constexpr uint64_t kForwardTileCap = 512u;
constexpr uint64_t kGradTileCap = 128u;

// Largest tile whose aligned footprint fits the budget. ``row_bytes`` is the
// unaligned per-edge figure used for the proportional estimate, and
// ``aligned_bytes`` the rounded footprint InitBuffer really allocates.
template <typename RowBytesOf, typename AlignedBytesOf>
bool FitTile(uint64_t budget, uint64_t params, int64_t limit, uint64_t cap,
             RowBytesOf row_bytes, AlignedBytesOf aligned_bytes, uint64_t* tile)
{
    if (params + aligned_bytes(1u) > budget) {
        return false;
    }
    uint64_t value = (budget - params) / row_bytes();
    value = std::min<uint64_t>(value, cap);
    // Empty edge lists still need a legal tiling for a launch whose grid is one
    // block; the device exits on E == 0.
    value = std::min<uint64_t>(value, std::max<uint64_t>(static_cast<uint64_t>(limit), 1u));
    while (value > 0u && params + aligned_bytes(value) > budget) {
        --value;
    }
    if (value < 1u) {
        return false;
    }
    *tile = value;
    return true;
}

// The forward and gradient variants differ only in the row bytes they charge,
// so one call selects the tile for either shape contract.
inline bool FitBasisTile(uint64_t budget, const UbShape& shape, int64_t edges, int64_t dims,
                         int64_t support, uint64_t params, uint64_t cap, bool gradient,
                         uint64_t* tile)
{
    if (gradient) {
        return FitTile(budget, params, edges, cap,
                       [&] { return GradRowBytes(shape, dims, support); },
                       [&](uint64_t value) {
                           return GradAlignedBytes(shape, value, dims, support);
                       },
                       tile);
    }
    return FitTile(budget, params, edges, cap,
                   [&] { return ForwardRowBytes(shape, dims, support); },
                   [&](uint64_t value) {
                       return ForwardAlignedBytes(shape, value, dims, support);
                   },
                   tile);
}

// Tiling of one launch: a pure function of E, D, degree and the element type.
// The kernel never reads the knot values, so kernel_size and opened only gate
// the shape contract. ``blocks`` is the grid size the caller launches with.
template <typename Tiling>
bool PlanBasis(int64_t edges, int64_t dims, int64_t degree, SplineDType dtype, bool gradient,
               Tiling* tiling, uint32_t* blocks)
{
    const int64_t support = ComputeSupport(degree, dims);
    if (support <= 0 || edges < 0) {
        return false;
    }
    if (static_cast<uint64_t>(edges) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(support) > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    LaunchShape grid;
    if (!ComputeLaunchShape(edges, &grid)) {
        return false;
    }

    const UbShape shape = UbShapeOf(dtype);
    const uint64_t params = ParameterBytes(dims);
    const bool small = !shape.staging && dims <= 4 && support <= 81;
    const uint64_t cap = small ? (gradient ? kGradTileCap : kForwardTileCap)
                               : std::numeric_limits<uint64_t>::max();
    uint64_t tile = 0;
    if (!FitBasisTile(grid.budget, shape, edges, dims, support, params, cap, gradient, &tile)) {
        return false;
    }

    tiling->edges = static_cast<uint32_t>(edges);
    tiling->dims = static_cast<uint32_t>(dims);
    tiling->support = static_cast<uint32_t>(support);
    tiling->degree = static_cast<uint32_t>(degree);
    tiling->rowsPerCore = grid.rows_per_core;
    tiling->tileRows = static_cast<uint32_t>(tile);
    *blocks = grid.block_dim;
    return true;
}

}  // namespace spline
}  // namespace experimental
}  // namespace opsgnn

#endif  // OPSGNN_EXPERIMENTAL_COMMON_SPLINE_BASIS_TILING_H
