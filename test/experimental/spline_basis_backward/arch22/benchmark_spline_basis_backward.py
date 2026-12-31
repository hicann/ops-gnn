# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of ``spline_basis_backward`` on the arch22 build (A2/A3, dav-2201).

It measures the gradient with respect to ``pseudo`` for the same 3-dimension input.
The device selection, the warm-up and the median reduction are shared with the
other spline operators in ``common.spline_benchmark``; this module only builds
the inputs.
"""

import torch

from common.spline_benchmark import main


def _prepare(api, args, dtype, device):
    """Build the inputs of the timed launch and return ``(callable, label)``."""
    pseudo = torch.rand((args.edges, 3), device=device, dtype=dtype)
    kernel_size = torch.full((3,), 5, device=device, dtype=torch.int64)
    opened = torch.ones((3,), device=device, dtype=torch.uint8)
    grad_basis = torch.rand((args.edges, 8), device=device, dtype=dtype)
    return (lambda: api.experimental.spline_basis_backward(
        grad_basis, pseudo, kernel_size, opened, 1)), "grad_pseudo"


if __name__ == "__main__":
    main("spline_basis_backward", _prepare)
