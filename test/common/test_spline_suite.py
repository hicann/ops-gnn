# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Loaders shared by the experimental spline test modules.

Every operator directory keeps its own ``golden.py``, and every operator has an
``arch22`` and an ``arch35`` test module. Both facts make plain imports
ambiguous - six ``golden`` modules would collide in ``sys.modules`` and the two
architectures contain same-named test modules - so the loaders here take the
test file and resolve its sibling by path under a unique module name.

The ``arch35`` modules do not own a second copy of the cases: the operator
contract is architecture independent, so ``arch22_module`` re-binds the arch22
module and the 950 build runs the same cases against the arch35 kernels.

The module keeps the ``test_`` name prefix even though it only defines helpers:
that prefix is what CodeCheck uses to treat a file as test code, and pytest
collects nothing from it because no name starts with ``Test``.
"""

import importlib.util
import runpy
from pathlib import Path

import pytest
import torch

# Output dtypes every case of this family is parametrised over.
DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# (edges, inputs, outputs, support, kernels) shapes the weighting family shares.
# S = (degree + 1) ** D, so S is a power of the same base and the operator only
# requires index < K. Operators that need extra shapes append them to
# ``SHAPES``; keeping the common five here means the six case tables cannot
# drift apart.
SHAPES = [
    pytest.param(64, 8, 16, 9, 5, id="pyg_default"),
    pytest.param(1, 1, 1, 1, 1, id="single_edge_channel"),
    pytest.param(0, 4, 8, 9, 3, id="empty_edges"),
    pytest.param(256, 32, 64, 27, 7, id="wide_features"),
    pytest.param(512, 8, 8, 8, 16, id="fp32_cache_path"),
]


def _load(path, suffix):
    """Execute ``path`` as a module named after its operator and directory."""
    path = Path(path).resolve()
    name = "_spline_{}_{}_{}".format(path.parent.parent.name, path.stem, suffix)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_golden(test_file):
    """Import the ``golden.py`` next to a test module."""
    return _load(Path(test_file).resolve().parent / "golden.py", "arch22")


def arch22_module(test_file):
    """Execute the arch22 counterpart of an arch35 test module and return its globals."""
    arch22 = Path(test_file).resolve().parents[1] / "arch22" / Path(test_file).name
    return runpy.run_path(str(arch22))
