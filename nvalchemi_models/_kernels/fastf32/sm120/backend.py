# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120 FastF32 backend declarations."""

from nvalchemi_models._kernels.fastf32.fp16x3._backend_contract import FP16x3Backend

# The 32-wide fold fits SM120 shared memory. This backend remains opt-in.
FP16X3_BACKEND = FP16x3Backend(
    name="fp16x3_mma_sm120",
    capability=(12, 0),
    module="nvalchemi_models._kernels.fastf32.common.mma_fp16x3",
    entry="gemm_fp16x3_mma",
    options={"gpu_arch": "sm_120", "fold_k": 32},
    opt_in="PET_DEV_FP16X3_SM120",
    gated="nvalchemi_models._kernels.fastf32.common.mma_fp16x3_swiglu",
)
