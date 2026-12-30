# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 (arch22) unit tests for ``ops_gnn.fps``."""

import importlib.util
import os

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "_golden_fps_arch22",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.py"),
)
_golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_golden)

ALL_DTYPES = [torch.float16, torch.float32, torch.float64]


def check(condition, message):
    """Fail a case without using the ``assert`` statement (code-check rule)."""
    if not condition:
        raise AssertionError(message)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("shape", [(16, 3), (64, 8), (256, 32), (512, 128)])
@pytest.mark.parametrize("ratio", [0.125, 0.25, 0.5])
def test_single_batch_deterministic(npu_api, dtype, shape, ratio):
    torch.manual_seed(2026)
    src = torch.randn(shape, dtype=dtype)
    actual = npu_api.fps(src.npu(), ratio=ratio, random_start=False).cpu()
    if dtype != torch.float32:
        expected = _golden.fps(src, ratio=ratio, random_start=False)
        check(torch.equal(actual, expected),
              f"fps {dtype} {shape} ratio={ratio}: exact sequence mismatch")
    else:
        ok, msg = _golden.verify_fps_optimality(src, actual, ratio=ratio)
        check(ok, f"fps float32 {shape} ratio={ratio}: {msg}")


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_multi_batch_and_ptr(npu_api, dtype):
    torch.manual_seed(42)
    src = torch.randn(300, 16, dtype=dtype)
    batch = torch.cat([
        torch.zeros(75, dtype=torch.long),
        torch.ones(125, dtype=torch.long),
        torch.full((100,), 2, dtype=torch.long),
    ])
    ptr = torch.tensor([0, 75, 200, 300], dtype=torch.long)

    out_batch = npu_api.fps(src.npu(), batch=batch.npu(), ratio=0.25, random_start=False).cpu()
    out_ptr = npu_api.fps(src.npu(), ptr=ptr.npu(), ratio=0.25, random_start=False).cpu()
    check(torch.equal(out_batch, out_ptr), f"{dtype}: batch and ptr paths must agree")

    if dtype != torch.float32:
        expected = _golden.fps(src, ptr=ptr, ratio=0.25, random_start=False)
        check(torch.equal(out_batch, expected), f"{dtype}: multi-batch exact mismatch")
    else:
        ok, msg = _golden.verify_fps_optimality(src, out_batch, ptr=ptr, ratio=0.25)
        check(ok, f"float32 multi-batch: {msg}")


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_per_batch_tensor_ratio(npu_api, dtype):
    torch.manual_seed(7)
    src = torch.randn(160, 8, dtype=dtype)
    ptr = torch.tensor([0, 40, 100, 160], dtype=torch.long)
    ratio = torch.tensor([0.25, 0.5, 0.125], dtype=torch.float32)
    actual = npu_api.fps(src.npu(), ptr=ptr.npu(), ratio=ratio.npu(), random_start=False).cpu()
    ok, msg = _golden.verify_fps_optimality(src, actual, ptr=ptr, ratio=ratio)
    check(ok, f"{dtype} per-batch ratio: {msg}")


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_random_start_valid_range(npu_api, dtype):
    torch.manual_seed(11)
    src = torch.randn(128, 4, dtype=dtype)
    ptr = torch.tensor([0, 64, 128], dtype=torch.long)
    actual = npu_api.fps(src.npu(), ptr=ptr.npu(), ratio=0.25, random_start=True).cpu()
    check(actual.shape == (32,) and actual.dtype == torch.long,
          f"unexpected shape/dtype: {tuple(actual.shape)} {actual.dtype}")
    check(bool(((actual[:16] >= 0) & (actual[:16] < 64)).all().item()), "batch 0 out of range")
    check(bool(((actual[16:] >= 64) & (actual[16:] < 128)).all().item()), "batch 1 out of range")


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_empty_input_and_empty_segment(npu_api, dtype):
    empty = torch.empty(0, 4, dtype=dtype, device="npu")
    out = npu_api.fps(empty, ratio=0.5, random_start=False)
    check(out.numel() == 0 and out.dtype == torch.long, "empty input must yield empty int64")

    src = torch.randn(40, 4, dtype=dtype)
    ptr = torch.tensor([0, 20, 20, 40], dtype=torch.long)
    actual = npu_api.fps(src.npu(), ptr=ptr.npu(), ratio=0.5, random_start=False).cpu()
    ok, msg = _golden.verify_fps_optimality(src, actual, ptr=ptr, ratio=0.5)
    check(ok, f"empty middle segment ({dtype}): {msg}")


def test_1d_input_and_validation(npu_api):
    src_1d = torch.linspace(0.0, 10.0, 32, dtype=torch.float32)
    out = npu_api.fps(src_1d.npu(), ratio=0.25, random_start=False).cpu()
    ok, msg = _golden.verify_fps_optimality(src_1d, out, ratio=0.25)
    check(ok, f"1D input: {msg}")

    with pytest.raises(TypeError):
        npu_api.fps(torch.arange(16, dtype=torch.int32, device="npu"), ratio=0.5)
    with pytest.raises(ValueError):
        npu_api.fps(torch.randn(16, 3, device="npu"), ratio=0.0)
    with pytest.raises(ValueError):
        npu_api.fps(torch.randn(16, 3, device="npu"), ratio=1.5)
    with pytest.raises(ValueError):
        npu_api.fps(torch.randn(16, 3), ratio=0.5)


def test_non_representable_scalar_ratio_quantization(npu_api):
    """FP16/FP64 scalar ratios must quantize to src.dtype before float32 degree multiply."""
    src_f16 = torch.randn(10000, 3, dtype=torch.float16, device="npu")
    out_single = npu_api.fps(src_f16, ratio=0.5003, random_start=False)
    check(out_single.numel() == 5005,
          f"FP16 single-batch ratio=0.5003 expected 5005, got {out_single.numel()}")

    ptr = torch.tensor([0, 10000], dtype=torch.long, device="npu")
    out_batch = npu_api.fps(src_f16, ptr=ptr, ratio=0.5003, random_start=False)
    check(out_batch.numel() == 5005,
          f"FP16 batched ratio=0.5003 expected 5005, got {out_batch.numel()}")

    import ops_gnn

    def _scripted_fps(x: torch.Tensor) -> torch.Tensor:
        return ops_gnn.fps(x, ratio=0.5, random_start=False)

    scripted = torch.jit.script(_scripted_fps)
    src_f64 = torch.randn(10000, 3, dtype=torch.float64, device="npu")
    out_script = scripted(src_f64)
    check(out_script.numel() == 5000,
          f"FP64 TorchScript ratio=0.5 expected 5000, got {out_script.numel()}")

    with pytest.raises(TypeError):
        npu_api.fps(torch.randn(16, 3, dtype=torch.bfloat16, device="npu"), ratio=0.5)
