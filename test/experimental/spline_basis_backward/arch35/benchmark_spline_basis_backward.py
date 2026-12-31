# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Benchmark of ``spline_basis_backward`` on the arch35 build (950, dav-3510).

The benchmark inputs are target independent, so the arch22 module owns the one
implementation and this entry only selects the 950 kernels through the arch35
build of ``ops_gnn``.
"""

from common.test_spline_suite import arch22_module

_SHARED = arch22_module(__file__)

if __name__ == "__main__":
    _SHARED["main"]("spline_basis_backward", _SHARED["_prepare"])
