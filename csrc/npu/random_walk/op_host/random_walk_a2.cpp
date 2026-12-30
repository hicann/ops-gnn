/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifdef OPSGNN_DAV_2201

#include "random_walk.h"

#include "random_walk/op_kernel/arch22/random_walk.h"

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <tuple>

#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"

namespace opsgnn {

namespace {

// Native Uniform advances by 12 words (its requested increment rounded to a
// four-word boundary), independently of shape. The source adapter used this
// value so interleaved torch.rand calls see the identical following values;
// the shared AcquirePhiloxState() uses the arch35 increment of 4 and cannot be
// reused here.
constexpr uint64_t kRandomWalkRngIncrement = 12;

std::pair<uint64_t, uint64_t> AcquireWalkPhiloxState(c10::DeviceIndex deviceIndex)
{
    auto* generator = at_npu::detail::getDefaultNPUGenerator(deviceIndex)
                          .get<at_npu::NPUGeneratorImpl>();
    std::lock_guard<std::mutex> lock(generator->mutex_);
    return generator->philox_engine_inputs(kRandomWalkRngIncrement);
}

// Source TilingFunc (op_host/random_walk.cpp), reproduced field by field.
//
// The aclnn framework ran this once per operator call and passed both the
// tiling struct and context->SetBlockDim(blocks) out of band. Direct launch has
// no such channel, so the host recomputes the same struct and blocks value for
// every phase. `n` is the row-pointer length minus one of the tensor in the
// rowptr slot for that call: the seed tensor in phase 4, exactly as the source
// passed it, because walksPerCore (and therefore first/last) derives from it.
struct RandomWalkPlan {
    RandomWalkTilingData data;
    uint32_t blocks;
};

RandomWalkPlan ComputeTiling(uint32_t n, uint32_t e, uint32_t s, uint32_t len, uint32_t phase,
                             uint32_t outputMode, uint32_t lineElements, uint32_t cores,
                             float p, float q, uint32_t writeEdges)
{
    if (cores == 0) cores = 1;
    // Each physical output row is 64-byte aligned, so whole walks can be
    // distributed individually without sharing writable DCache lines.
    uint32_t blocks = std::min(cores, std::max(1U, s));
    uint32_t walksPerCore = (s + blocks - 1) / blocks;
    const uint32_t checkBlocks = std::min(40U, cores);
    if (outputMode) {
        blocks = cores;
        walksPerCore = ((s + blocks - 1) / blocks + 15) / 16 * 16;
        blocks = (s + walksPerCore - 1) / walksPerCore;
    }
    if (phase == 0) blocks = checkBlocks;

    RandomWalkPlan plan{};
    plan.blocks = blocks;
    plan.data.numNodes = n;
    plan.data.numEdges = e;
    plan.data.numWalks = s;
    plan.data.walkLength = len;
    plan.data.nodesPitch = outputMode ? (s + 15) / 16 * 16
                                      : (len + lineElements) / lineElements * lineElements;
    plan.data.edgesPitch = outputMode ? (s + 15) / 16 * 16
                                      : (len + lineElements - 1) / lineElements * lineElements;
    plan.data.walksPerCore = walksPerCore;
    plan.data.phase = phase;
    plan.data.checkBlocks = checkBlocks;
    plan.data.p = p;
    plan.data.q = q;
    plan.data.outputMode = outputMode;
    plan.data.writeEdges = writeEdges;
    return plan;
}

// Resolve the ACL stream for a direct launch and drain torch_npu's deferred
// task queue first.
//
// The kernel reads tensors this host produced moments earlier with queued
// `contiguous()` / `view()` / `rand()` / `empty()` calls on the same stream
// handle. torch_npu keeps those in a deferred task queue until it is flushed,
// so a raw <<<>>> launch on the bare handle would overtake them.
// NPUStream::stream(true) is the documented "with out empty taskQ" conversion:
// it flushes the queue and only then returns the stream (no-op when the queue
// is empty). Same pattern as RadiusA2Stream / KnnA2Stream / GridA2Stream /
// GraclusA2Stream; see AGENT_HANDOFF §6-C.
aclrtStream RandomWalkA2Stream(c10::DeviceIndex device_index)
{
    aclrtStream stream = c10_npu::getCurrentNPUStream(device_index).stream(true);
    TORCH_CHECK(stream != nullptr, "random_walk: a valid current NPU stream is required");
    return stream;
}

void ValidateRandomWalkInputs(const torch::Tensor& rowptr,
                              const torch::Tensor& col,
                              const torch::Tensor& start,
                              int64_t walkLength, double p, double q)
{
    for (const auto& item : {std::make_pair(&rowptr, "rowptr"),
                             std::make_pair(&col, "col"),
                             std::make_pair(&start, "start")}) {
        TORCH_CHECK(item.first->device().type() == c10::DeviceType::PrivateUse1,
                    item.second, " must be an NPU tensor");
        TORCH_CHECK(item.first->dim() == 1, item.second, " must be one-dimensional");
    }
    TORCH_CHECK(col.device() == rowptr.device() && start.device() == rowptr.device(),
                "random_walk_npu: inputs must share an NPU device");
    // torch_cluster CUDA random_walk uses data_ptr<int64_t>() for all three
    // index tensors, so only int64 is accepted.
    TORCH_CHECK(rowptr.scalar_type() == at::kLong &&
                    col.scalar_type() == at::kLong &&
                    start.scalar_type() == at::kLong,
                "random_walk_npu: CSR inputs must have dtype int64");
    TORCH_CHECK(rowptr.numel() >= 1, "random_walk_npu: expected 1D CSR inputs");
    TORCH_CHECK(walkLength >= 0 && walkLength <= INT32_MAX,
                "random_walk_npu: invalid walk length");
    TORCH_CHECK(std::isfinite(p) && std::isfinite(q) && p > 0.0 && q > 0.0,
                "random_walk_npu: p and q must be positive finite numbers");
    // The arch22 kernel evaluates the node2vec weights in float32
    // (1.0f / p and 1.0f / q), so the doubles must survive that conversion.
    const float p32 = static_cast<float>(p), q32 = static_cast<float>(q);
    TORCH_CHECK(std::isfinite(p32) && p32 > 0.0f && std::isfinite(1.0f / p32),
                "random_walk_npu: p must remain a finite positive float32 weight");
    TORCH_CHECK(std::isfinite(q32) && q32 > 0.0f && std::isfinite(1.0f / q32),
                "random_walk_npu: q must remain a finite positive float32 weight");
    // Keep the accepted p/q range identical to arch35, whose 32-bit sampler
    // rejects any normalized transition weight below 1/2**32. Without this the
    // float CDF silently collapses such weights to zero (or to inf).
    const long double return_weight = 1.0L / static_cast<long double>(p);
    const long double distant_weight = 1.0L / static_cast<long double>(q);
    const long double max_weight = std::max(std::max(return_weight, 1.0L), distant_weight);
    const long double min_probability =
        std::min(std::min(return_weight, 1.0L), distant_weight) / max_weight;
    TORCH_CHECK(min_probability >= std::ldexp(1.0L, -32),
                "random_walk_npu: normalized transition probability ",
                static_cast<double>(min_probability),
                " is below the 1/2**32 resolution of the sampler; "
                "p and q are too extreme to preserve relative transition weights");
}

template <typename LaunchFn>
at::Tensor PrepareRandomWalkDraws(const torch::Tensor& start, const at::Tensor& ci,
                                  const at::Tensor& starts, c10::DeviceIndex deviceIndex,
                                  int64_t num_nodes, int64_t count, int64_t walkLength,
                                  int64_t steps, bool vector_rng, int64_t& output_mode,
                                  at::Tensor& seed_device, LaunchFn&& launch)
{
    if (!vector_rng) {
        auto random = at::rand({count, walkLength}, start.options().dtype(at::kFloat));
        return output_mode ? random.transpose(0, 1).contiguous() : random;
    }
    const bool fused_rng = output_mode && ci.numel() == num_nodes * 4 &&
        num_nodes <= 1048576 && walkLength >= 64 && steps >= num_nodes * 8;
    if (fused_rng) output_mode = 3;
    at::Tensor random = fused_rng
        ? at::empty({4}, start.options().dtype(at::kFloat))
        : (output_mode ? at::empty({walkLength, count}, start.options().dtype(at::kFloat))
                       : at::empty({count, walkLength}, start.options().dtype(at::kFloat)));
    auto seed_cpu = at::empty({4}, at::TensorOptions().dtype(at::kInt)
                                       .device(at::kCPU).pinned_memory(true));
    auto state = AcquireWalkPhiloxState(deviceIndex);
    auto* words = seed_cpu.data_ptr<int32_t>();
    words[0] = static_cast<int32_t>(state.first);
    words[1] = static_cast<int32_t>(state.first >> 32);
    words[2] = static_cast<int32_t>(state.second);
    words[3] = static_cast<int32_t>(state.second >> 32);
    seed_device = seed_cpu.to(start.device(), at::kInt, true, false);
    auto random_words = random.view(at::kInt).reshape({fused_rng ? 4 : steps});
    launch(seed_device.data_ptr(), ci.data_ptr(), starts.data_ptr(), random.data_ptr(),
           random_words.data_ptr(), 3, static_cast<uint32_t>(ci.numel()),
           static_cast<uint32_t>(count), 4, static_cast<uint32_t>(output_mode),
           16, /*wideIndex=*/false);
    return random;
}

int64_t SelectOutputMode(const torch::Tensor& start, int64_t num_nodes, int64_t num_edges,
                         int64_t count, int64_t steps, double p, double q)
{
    const bool shard_shape = (num_edges == num_nodes * 8 && num_nodes <= 524288) ||
        (num_edges == num_nodes * 4 && num_nodes <= 1048576 && count >= 65536);
    // The output-mode/pairs fast path is implemented on the int32 index
    // specialization. random_walk_npu narrows the validated int64 indices for
    // the launch, so this branch is live for the public int64 contract.
    const bool eligible = start.scalar_type() == at::kInt &&
        p == 1.0 && q == 1.0 && num_nodes >= 8192 && shard_shape &&
        (num_nodes & (num_nodes - 1)) == 0 && num_edges % 32768 == 0 &&
        count >= 8192 && count <= 262144 && steps >= 32768;
    return eligible ? 1 : 0;
}

template <typename LaunchFn>
std::tuple<torch::Tensor, torch::Tensor> LaunchRandomWalkPhases(
    const torch::Tensor& rp, const torch::Tensor& ci, const torch::Tensor& starts,
    const torch::Tensor& random, const torch::Tensor& walks, const torch::Tensor& e_ids,
    int64_t num_nodes, int64_t count, int64_t walkLength, int64_t steps,
    int64_t line_elements, int64_t nodes_pitch, int64_t output_mode, double p, double q,
    const LaunchFn& launch, bool widenOutput, bool needEdgeIndices)
{
    const int64_t parts = ci.numel() / 32768;
    const int64_t flag_count = output_mode
        ? 640 + nodes_pitch + 80 * parts + 3 * (nodes_pitch + 640 * (parts + 1)) : 640;
    const bool paired_walk = output_mode && ci.numel() == num_nodes * 4 &&
        num_nodes <= 1048576 && walkLength >= 64 && walkLength % 2 == 0 && steps >= num_nodes * 8;
    auto flags = at::empty({flag_count + (paired_walk ? ci.numel() * 4 : 0)}, starts.options().dtype(at::kInt));
    const uint32_t n32 = static_cast<uint32_t>(num_nodes), e32 = static_cast<uint32_t>(ci.numel());
    const uint32_t s32 = static_cast<uint32_t>(count), le32 = static_cast<uint32_t>(line_elements);
    const bool wideIndex = starts.scalar_type() == at::kLong;
    if (paired_walk) {
        launch(rp.data_ptr(), ci.data_ptr(), starts.data_ptr(), random.data_ptr(),
               flags.data_ptr(), n32, e32, s32, 5, static_cast<uint32_t>(output_mode), le32, wideIndex);
    }
    const bool check_regular = num_nodes > 0 && ci.numel() > 0 && ci.numel() % num_nodes == 0 &&
        steps >= 32768 && num_nodes <= steps / 2 && ((p == 1.0 && q == 1.0) || ci.numel() == num_nodes);
    if (check_regular) {
        launch(rp.data_ptr(), ci.data_ptr(), starts.data_ptr(), random.data_ptr(),
               flags.data_ptr(), n32, e32, s32, 0, static_cast<uint32_t>(output_mode), le32, wideIndex);
    }
    launch(rp.data_ptr(), ci.data_ptr(), starts.data_ptr(), random.data_ptr(),
           flags.data_ptr(), n32, e32, s32, check_regular ? 2U : 1U,
           static_cast<uint32_t>(output_mode), le32, wideIndex);
    const auto edge_options = at::TensorOptions().dtype(at::kLong).device(starts.device());
    const bool widen = starts.scalar_type() == at::kInt && widenOutput;
    if (output_mode) {
        auto walks_out = widen ? walks.to(at::kLong) : walks;
        auto nodes_out = walks_out.narrow(1, 0, count).transpose(0, 1);
        if (!needEdgeIndices) return {nodes_out, at::empty({count, 0}, edge_options)};
        auto e_ids_out = widen ? e_ids.to(at::kLong) : e_ids;
        return {nodes_out, e_ids_out.narrow(1, 0, count).transpose(0, 1)};
    }
    auto walks_out = widen ? walks.to(at::kLong) : walks;
    auto nodes_out = walks_out.narrow(1, 0, walkLength + 1);
    if (!needEdgeIndices) return {nodes_out, at::empty({count, 0}, edge_options)};
    auto e_ids_out = widen ? e_ids.to(at::kLong) : e_ids;
    return {nodes_out, e_ids_out.narrow(1, 0, walkLength)};
}

std::tuple<torch::Tensor, torch::Tensor> RunRandomWalkA2(
    const torch::Tensor& rowptr, const torch::Tensor& col, const torch::Tensor& start,
    int64_t walkLength, double p, double q, c10::DeviceIndex deviceIndex,
    bool widenOutput, bool needEdgeIndices)
{
    const int64_t count = start.numel(), num_nodes = rowptr.numel() - 1;
    const int64_t line_elements = 64 / start.element_size(), steps = count * walkLength;
    int64_t output_mode = SelectOutputMode(start, num_nodes, col.numel(), count, steps, p, q);
    const int64_t nodes_pitch = output_mode ? (count + 15) / 16 * 16 :
        ((walkLength + line_elements) / line_elements) * line_elements;
    const int64_t edges_pitch = output_mode ? nodes_pitch :
        ((walkLength + line_elements - 1) / line_elements) * line_elements;
    auto walks = output_mode ? at::empty({walkLength + 1, nodes_pitch}, start.options())
                             : at::empty({count, nodes_pitch}, start.options());
    // With return_edge_indices=False the kernel skips every edge-id store, so
    // the buffer is only a pointer target; the public result is a {S, 0} stub.
    auto e_ids = !needEdgeIndices
        ? at::empty({1}, start.options())
        : (output_mode ? at::empty({walkLength, edges_pitch}, start.options())
                       : at::empty({count, edges_pitch}, start.options()));
    auto rp = rowptr.contiguous(), ci = col.contiguous(), starts = start.contiguous();
    const uint32_t cores = std::max(1U, platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv());
    const auto launch = [&](const void* rowptrSlot, const void* colSlot, const void* startSlot,
                            void* randomSlot, void* flagsSlot, uint32_t n, uint32_t e,
                            uint32_t s, uint32_t phase, uint32_t mode,
                            uint32_t lineElementsThisCall, bool wideIndex) {
        const RandomWalkPlan plan = ComputeTiling(
            n, e, s, static_cast<uint32_t>(walkLength), phase, mode, lineElementsThisCall,
            cores, static_cast<float>(p), static_cast<float>(q), needEdgeIndices ? 1U : 0U);
        LaunchRandomWalk(rowptrSlot, colSlot, startSlot, randomSlot,
                         walks.data_ptr(), e_ids.data_ptr(), flagsSlot,
                         wideIndex, plan.data, plan.blocks, RandomWalkA2Stream(deviceIndex));
    };
    // Kernel-side Philox draws likewise require the int32 specialization.
    const bool flat_vector_rng = !output_mode && start.scalar_type() == at::kInt &&
        p == 1.0 && q == 1.0 && count >= 8192 && steps >= 32768 && walkLength % 16 == 0;
    const bool vector_rng = (output_mode || flat_vector_rng) && walkLength % 4 == 0 &&
        steps <= UINT32_MAX &&
        c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None;
    at::Tensor seed_device;
    at::Tensor random = PrepareRandomWalkDraws(
        start, ci, starts, deviceIndex, num_nodes, count, walkLength, steps,
        vector_rng, output_mode, seed_device, launch);
    return LaunchRandomWalkPhases(
        rp, ci, starts, random, walks, e_ids, num_nodes, count, walkLength, steps,
        line_elements, nodes_pitch, output_mode, p, q, launch, widenOutput, needEdgeIndices);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> random_walk_npu(
    const torch::Tensor& rowptr, const torch::Tensor& col, const torch::Tensor& start,
    int64_t walkLength, double p, double q, bool returnEdgeIndices, bool neighborsSorted)
{
    // arch22 scans a CSR row linearly, so the neighbor-order hint has no
    // effect here; sorted and unsorted neighbors yield identical results.
    (void)neighborsSorted;
    ValidateRandomWalkInputs(rowptr, col, start, walkLength, p, q);
    const c10::DeviceGuard device_guard(start.device());
    const int64_t count = start.numel();
    if (count == 0) {
        return {at::empty({0, walkLength + 1}, start.options()),
                at::empty({0, returnEdgeIndices ? walkLength : 0}, start.options())};
    }
    if (walkLength == 0) {
        return {start.contiguous().view({count, 1}), at::empty({count, 0}, start.options())};
    }
    TORCH_CHECK(rowptr.numel() - 1 <= INT32_MAX && col.numel() <= INT32_MAX && count <= INT32_MAX,
                "random_walk_npu: shape exceeds tiling range");
    // torch_cluster CUDA scales rowptr/col/start in int64; the arch22 fast
    // paths run on the int32 index specialization (output-mode/pairs and the
    // kernel-side RNG), so narrow the already range-checked indices for the
    // launch and widen the outputs back to int64.
    auto narrow = [](const at::Tensor& tensor) {
        return tensor.scalar_type() == at::kInt ? tensor : tensor.to(at::kInt);
    };
    auto rowptr_work = narrow(rowptr);
    auto col_work = narrow(col);
    auto start_work = narrow(start);
    return RunRandomWalkA2(rowptr_work, col_work, start_work, walkLength, p, q,
                           start.device().index(), start.scalar_type() == at::kLong,
                           returnEdgeIndices);
}

}  // namespace opsgnn

#endif  // OPSGNN_DAV_2201
