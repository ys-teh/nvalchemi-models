# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact shared capability declarations for FastF32 families."""

import subprocess
import sys

import pytest

from nvalchemi_models._kernels.fastf32 import registry
from nvalchemi_models._kernels.fastf32.linear import _registry as linear


def test_shared_linear_backends_use_named_exact_capabilities():
    assert getattr(registry, "SM80", None) == (8, 0)
    assert getattr(registry, "SM90", None) == (9, 0)
    assert linear.supported_capabilities() == (registry.SM80, registry.SM90)
    assert linear.get_backend_for_capability(registry.SM80).name == "sm80"
    assert linear.get_backend_for_capability(registry.SM90).name == "sm90"
    with pytest.raises(RuntimeError, match="no native backend for sm_86"):
        linear.get_backend_for_capability((8, 6))


def test_bf16x6_backend_can_load_before_fp16x3():
    script = """
from nvalchemi_models._kernels.fastf32.linear._registry import get_backend_for_capability

assert get_backend_for_capability((8, 0)).name == "sm80"
assert get_backend_for_capability((9, 0)).name == "sm90"

from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear
assert FP16x3Linear.__name__ == "FP16x3Linear"
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script
