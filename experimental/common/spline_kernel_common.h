/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Device-side primitives shared by the six spline kernels.
//
// Every kernel pipes its UB rows through the same five handshakes, rounds the
// same 32B pitch, and the two basis kernels evaluate the same cubic B-spline
// polynomial in f32. Those pieces were byte-identical in each kernel header,
// including the event that gates them, so they live here once. The event id is
// a parameter because a kernel that overlaps two independent streams numbers
// its events differently; the default is the single-stream case.
//
// Everything is in an anonymous namespace, as the kernel headers themselves
// are: each kernel is one translation unit and nothing here may leak into
// another object file.
#ifndef OPSGNN_EXPERIMENTAL_COMMON_SPLINE_KERNEL_COMMON_H
#define OPSGNN_EXPERIMENTAL_COMMON_SPLINE_KERNEL_COMMON_H

namespace {

// Every UB buffer is padded to the Ascend 32 byte block.
__aicore__ inline uint32_t AlignUp32(uint32_t value) {
  return (value + 31u) / 32u * 32u;
}

__aicore__ inline uint32_t MinU32(uint32_t lhs, uint32_t rhs) {
  return lhs < rhs ? lhs : rhs;
}

__aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs) {
  return lhs < rhs ? lhs : rhs;
}

// One producer/consumer handshake pair. `event_id` distinguishes independent
// streams; a single-stream kernel keeps the default.
template <AscendC::HardEvent kEvent>
__aicore__ inline void SyncEvent(int32_t event_id) {
  AscendC::SetFlag<kEvent>(event_id);
  AscendC::WaitFlag<kEvent>(event_id);
}

// The scalar unit must not read UB before the copy landed.
__aicore__ inline void SyncMte2ToScalar(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::MTE2_S>(event_id);
}

// A vector op must not read a UB row before its copy landed.
__aicore__ inline void SyncMte2ToVector(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::MTE2_V>(event_id);
}

// The next copy into the same row must wait until the vector op consumed it.
__aicore__ inline void SyncVectorToMte2(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::V_MTE2>(event_id);
}

// The scalar unit must not read the staging row before the Cast wrote it.
__aicore__ inline void SyncVectorToScalar(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::V_S>(event_id);
}

// The vector unit must not read what the scalar unit is about to write.
__aicore__ inline void SyncScalarToVector(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::S_V>(event_id);
}

// The copy-out must observe every vector result of the tile.
__aicore__ inline void SyncVectorToMte3(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::V_MTE3>(event_id);
}

// The copy-out must observe the scalar stage that produced its addresses.
__aicore__ inline void SyncScalarToMte3(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::S_MTE3>(event_id);
}

// The next copy must wait for the scalar unit to finish reading the row.
__aicore__ inline void SyncScalarToMte2(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::S_MTE2>(event_id);
}

// A reused staging row is rewritten only after copy-out consumed the previous
// contents.
__aicore__ inline void SyncMte3ToVector(int32_t event_id = EVENT_ID0) {
  SyncEvent<AscendC::HardEvent::MTE3_V>(event_id);
}

// One core's slice of a one-dimensional row axis. ``valid`` is false when the
// caller's plan is unusable or this core owns no row, so the caller returns
// before touching a buffer.
//
// Declared at namespace scope because the per-kernel walk helpers return it and
// every kernel holds it by value.
struct CoreRange {
  uint64_t begin = 0;
  uint64_t end = 0;
  bool valid = false;
};

// The last core may have a padded endpoint beyond UINT32_MAX, so the range is
// computed and kept in 64 bits.
__aicore__ inline CoreRange SplineCoreRange(bool usable, uint32_t rows,
                                            uint32_t rows_per_core) {
  CoreRange range;
  if (!usable) {
    return range;
  }
  range.begin = static_cast<uint64_t>(AscendC::GetBlockIdx()) * rows_per_core;
  if (range.begin >= rows) {
    return range;
  }
  range.end = MinU64(range.begin + rows_per_core, rows);
  range.valid = true;
  return range;
}

// Floor split without a math library call.
__aicore__ inline void SplitFloor(float value, int64_t& integer,
                                  float& fraction) {
  const int64_t truncated = static_cast<int64_t>(value);
  float floor_value = static_cast<float>(truncated);
  if (floor_value > value) {
    integer = truncated - 1;
    floor_value -= 1.0f;
  } else {
    integer = truncated;
  }
  fraction = value - floor_value;
}

// Cubic B-spline basis for one dimension, in the same factored form the
// reference uses: degree 2 and 3 avoid subtracting nearly equal terms.
__aicore__ inline float BasisForward(float v, uint32_t k_mod, uint32_t degree) {
  if (degree == 1u) {
    return (k_mod == 0u) ? (1.0f - v) : v;
  }
  if (degree == 2u) {
    if (k_mod == 0u) {
      // Factoring avoids subtracting nearly equal terms when v approaches 1.
      const float t = 1.0f - v;
      return 0.5f * t * t;
    }
    if (k_mod == 1u) {
      return -v * v + v + 0.5f;
    }
    return 0.5f * v * v;
  }
  if (k_mod == 0u) {
    const float t = 1.0f - v;
    return t * t * t / 6.0f;
  }
  if (k_mod == 1u) {
    return (3.0f * v * v * v - 6.0f * v * v + 4.0f) / 6.0f;
  }
  if (k_mod == 2u) {
    return (-3.0f * v * v * v + 3.0f * v * v + 3.0f * v + 1.0f) / 6.0f;
  }
  return v * v * v / 6.0f;
}

// d/dv of BasisForward, in the same factored form.
__aicore__ inline float BasisBackward(float v, uint32_t k_mod, uint32_t degree) {
  if (degree == 1u) {
    return (k_mod == 0u) ? -1.0f : 1.0f;
  }
  if (degree == 2u) {
    if (k_mod == 0u) {
      return v - 1.0f;
    }
    if (k_mod == 1u) {
      return 1.0f - 2.0f * v;
    }
    return v;
  }
  if (k_mod == 0u) {
    // The derivative equals -0.5*(1-v)^2 without cancellation near v=1.
    const float t = 1.0f - v;
    return -0.5f * t * t;
  }
  if (k_mod == 1u) {
    return (3.0f * v * v - 4.0f * v) / 2.0f;
  }
  if (k_mod == 2u) {
    return (-3.0f * v * v + 2.0f * v + 1.0f) / 2.0f;
  }
  return v * v / 2.0f;
}

}  // namespace

#endif  // OPSGNN_EXPERIMENTAL_COMMON_SPLINE_KERNEL_COMMON_H
