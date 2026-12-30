# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference for the A2/A3 (arch22) ``fps`` contract.

The arch22 operator accepts the torch_cluster CUDA floating-point dtypes
(``float16``, ``float32``, ``float64``):

* non-float32 inputs (``float16``, ``float64``) are evaluated
  in double precision on NPU and reproduce the exact double-precision greedy
  farthest-point sequence (ties break to the smallest index),
* ``float32`` inputs run on the native AscendC kernel, whose step distances
  satisfy the float32 mixed-tolerance optimality check against the double
  reference.

This module imports nothing from ``ops_gnn``.
"""

from math import ceil
from typing import List, Optional, Tuple, Union

import torch


def _ptr_from_inputs(
    num_points: int,
    batch: Optional[torch.Tensor] = None,
    ptr: Optional[Union[torch.Tensor, List[int]]] = None,
    batch_size: Optional[int] = None,
) -> List[int]:
    if ptr is not None:
        return [int(v) for v in (ptr.cpu().tolist() if isinstance(ptr, torch.Tensor) else ptr)]
    if batch is None:
        return [0, num_points]
    b = batch.cpu().long()
    size = int(b.max().item()) + 1 if batch_size is None else int(batch_size)
    counts = torch.bincount(b, minlength=size).tolist()
    out = [0]
    for c in counts:
        out.append(out[-1] + int(c))
    return out


def _sample_counts(ptr_list: List[int], ratio: Union[float, torch.Tensor], src_dtype: torch.dtype) -> List[int]:
    degrees = [ptr_list[i + 1] - ptr_list[i] for i in range(len(ptr_list) - 1)]
    if isinstance(ratio, torch.Tensor):
        r = ratio.cpu()
        if r.numel() == 1:
            r = r.expand(len(degrees))
        deg_dtype = torch.float64 if r.dtype == torch.float64 else torch.float32
        prod = torch.tensor(degrees, dtype=deg_dtype) * r
        counts = torch.ceil(prod).long().tolist()
    else:
        val = float(ratio)
        if src_dtype == torch.float64:
            counts = [ceil(float(d) * val) for d in degrees]
        else:
            r_t = torch.scalar_tensor(val, dtype=src_dtype, device="cpu")
            prod = torch.tensor(degrees, dtype=torch.float32) * r_t
            counts = torch.ceil(prod).long().tolist()
    return [max(1, c) if d > 0 else 0 for d, c in zip(degrees, counts)]


def fps(
    src: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    ratio: Optional[Union[float, torch.Tensor]] = None,
    random_start: bool = False,
    batch_size: Optional[int] = None,
    ptr: Optional[Union[torch.Tensor, List[int]]] = None,
) -> torch.Tensor:
    """Return exact double-precision FPS indices for ``random_start=False``."""
    if random_start:
        raise ValueError("golden.fps deterministic reference requires random_start=False")
    if src.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    points = src.detach().cpu().reshape(src.size(0), -1).double()
    ptr_list = _ptr_from_inputs(points.size(0), batch=batch, ptr=ptr, batch_size=batch_size)
    counts = _sample_counts(ptr_list, 0.5 if ratio is None else ratio, src.dtype)
    chosen_all: List[int] = []
    for seg_idx, count in enumerate(counts):
        first, last = ptr_list[seg_idx], ptr_list[seg_idx + 1]
        if count == 0:
            continue
        seg = points[first:last]
        dist = torch.full((last - first,), float("inf"), dtype=torch.float64)
        cur = 0
        for step in range(count):
            chosen_all.append(first + cur)
            if step + 1 == count:
                break
            delta = seg - seg[cur]
            dist = torch.minimum(dist, (delta * delta).sum(dim=1))
            cur = int(torch.argmax(dist).item())
    return torch.tensor(chosen_all, dtype=torch.long)


def _verify_fps_segment(
    seg: torch.Tensor,
    first: int,
    last: int,
    seg_chosen: List[int],
    seg_idx: int,
    atol: float,
    rtol: float,
) -> Tuple[bool, str]:
    if seg_chosen[0] != first:
        return False, f"batch {seg_idx}: start {seg_chosen[0]} != {first}"
    dist = torch.full((last - first,), float("inf"), dtype=torch.float64)
    for step, idx in enumerate(seg_chosen):
        if not (first <= idx < last):
            return False, f"batch {seg_idx} step {step}: index {idx} out of [{first}, {last})"
        local = idx - first
        if step > 0:
            got_d = float(dist[local].item())
            max_d = float(dist.max().item())
            tol = atol + rtol * abs(max_d)
            if abs(got_d - max_d) > tol:
                return False, (
                    f"batch {seg_idx} step {step}: chosen dist {got_d} != max {max_d} "
                    f"(diff={abs(got_d - max_d)}, tol={tol})"
                )
        delta = seg - seg[local]
        dist = torch.minimum(dist, (delta * delta).sum(dim=1))
    return True, "ok"


def verify_fps_optimality(
    src: torch.Tensor,
    actual: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    ratio: Optional[Union[float, torch.Tensor]] = None,
    batch_size: Optional[int] = None,
    ptr: Optional[Union[torch.Tensor, List[int]]] = None,
) -> Tuple[bool, str]:
    """Verify FPS output structure and per-step farthest-distance optimality."""
    if actual.dtype != torch.long or actual.dim() != 1:
        return False, f"expected 1D int64 output, got {actual.dtype} {tuple(actual.shape)}"
    if src.numel() == 0:
        return (actual.numel() == 0), f"expected empty output, got {actual.numel()}"
    points = src.detach().cpu().reshape(src.size(0), -1).double()
    ptr_list = _ptr_from_inputs(points.size(0), batch=batch, ptr=ptr, batch_size=batch_size)
    counts = _sample_counts(ptr_list, 0.5 if ratio is None else ratio, src.dtype)
    expected_total = sum(counts)
    if actual.numel() != expected_total:
        return False, f"expected {expected_total} indices, got {actual.numel()}"
    act = actual.detach().cpu().tolist()
    offset = 0
    rtol = 2.0 ** -13 if src.dtype == torch.float32 else 0.0
    atol = 2.0 ** -13 if src.dtype == torch.float32 else 0.0
    for seg_idx, count in enumerate(counts):
        if count == 0:
            continue
        first, last = ptr_list[seg_idx], ptr_list[seg_idx + 1]
        seg_chosen = act[offset:offset + count]
        offset += count
        ok, msg = _verify_fps_segment(
            points[first:last], first, last, seg_chosen, seg_idx, atol, rtol
        )
        if not ok:
            return False, msg
    return True, "ok"
