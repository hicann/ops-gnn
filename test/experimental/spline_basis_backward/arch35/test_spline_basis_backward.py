# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Functional tests of ``spline_basis_backward`` on the arch35 build (950, dav-3510).

The operator contract is target independent, so the arch22 module owns the one
set of cases and the one float64 reference; this module re-binds that suite so
the 950 build runs the same cases against the arch35 kernels.
"""

from common.test_spline_suite import arch22_module

_SHARED = arch22_module(__file__)

TestSplineBasisBackward = _SHARED["TestSplineBasisBackward"]
