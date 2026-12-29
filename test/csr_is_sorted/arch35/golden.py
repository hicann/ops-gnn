# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure PyTorch CPU reference for ``csr_is_sorted``."""

import torch


def csr_is_sorted_reference(indptr, indices):
    """Return whether every row of a CSR matrix is non-decreasing."""
    bounds = indptr.detach().cpu().to(torch.int64).tolist()
    columns = indices.detach().cpu().to(torch.int64).tolist()
    if len(bounds) < 1:
        raise ValueError("indptr must hold at least one boundary")
    for row in range(len(bounds) - 1):
        begin = bounds[row]
        end = bounds[row + 1]
        for i in range(begin + 1, end):
            if columns[i - 1] > columns[i]:
                return False
    return True
