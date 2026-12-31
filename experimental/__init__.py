# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

__all__ = []

try:
    from .spline_basis import spline_basis
except ModuleNotFoundError as exc:
    if exc.name != __name__ + ".spline_basis":
        raise
else:
    __all__.append("spline_basis")

try:
    from .spline_basis_backward import spline_basis_backward
except ModuleNotFoundError as exc:
    if exc.name != __name__ + ".spline_basis_backward":
        raise
else:
    __all__.append("spline_basis_backward")
