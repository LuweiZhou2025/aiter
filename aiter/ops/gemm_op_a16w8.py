# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os

import torch
import torch.nn.functional as F
from torch import Tensor

from ..jit.core import compile_ops
from ..utility import dtypes
from .gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
from .quant import per_group_quant_hip


@compile_ops(
    "module_gemm_a16w8_asm",
    fc_name="gemm_a16w8_asm",
    ffi_type="ctypes",
)
def _gemm_a16w8_asm(
    A: Tensor,
    B: Tensor,
    B_scale: Tensor,
    out: Tensor,
) -> None: ...


def gemm_a16w8_asm(
    A: Tensor,
    B: Tensor,
    B_scale: Tensor,
    out: Tensor | None = None,
) -> Tensor:
    """out = (A @ B.T) * B_scale with BF16 activations and FP8 weights, for decode on gfx950.

    The activations stay in BF16, so there is no activation quantization step
    and no activation quantization error. The weights are read as FP8, half
    the bytes of BF16 weights.

    A: [M, K] bf16, contiguous, with M from 1 to 8.
    B: [N, K] torch.float8_e4m3fn, contiguous.
    B_scale: [N] or [N, 1] fp32, one scale per row of B.
    out: [M, N] bf16, contiguous. A new tensor is returned when out is None.

    The kernels cover (N, K) = (4608, 8192) and (8192, 2048). Other shapes,
    other GPUs and M above 8 raise a RuntimeError.
    """
    if B.dtype != torch.float8_e4m3fn:
        raise RuntimeError(
            f"gemm_a16w8_asm: B must be torch.float8_e4m3fn, got {B.dtype}"
        )
    if out is None:
        out = torch.empty(A.shape[0], B.shape[0], dtype=dtypes.bf16, device=A.device)
    if A.shape[0] == 0:
        return out
    _gemm_a16w8_asm(A, B, B_scale, out)
    return out


@functools.cache
def _a16w8_blockscale_max_m() -> int:
    return int(os.environ.get("AITER_A16W8_BLOCKSCALE_MAX_M", "64"))


@functools.cache
def _a16w8_blockscale_gfx942():
    try:
        from .flydsl import gemm_a16w8_blockscale
    except ImportError:
        return None
    return gemm_a16w8_blockscale


def gemm_a16w8_blockscale_bpreshuffle(
    X: Tensor,
    WQ: Tensor,
    w_scale: Tensor,
    dtype: torch.dtype = dtypes.bf16,
) -> Tensor:
    """Y[M, N] = X[M, K] @ dequant(WQ, w_scale)[N, :K].T with unquantized X.

    WQ and w_scale are a 128x128 block-scaled FP8 weight as
    gemm_a8w8_blockscale_bpreshuffle reads it: ``shuffle_weight(.., (16, 16))``
    bytes [N, KP], KP = K rounded up to 128 with zero columns past K, and FP32
    scales [ceil(N / 128), KP / 128]. dtype is the output's, BF16 or FP16.

    Up to AITER_A16W8_BLOCKSCALE_MAX_M rows (default 64; 0 turns it off), a BF16
    X with a BF16 output runs gfx942's FlyDSL A16W8 GEMM on X as it is, in the
    configuration of its tuned CSV (AITER_CONFIG_GEMM_A16W8_BLOCKSCALE). Other
    calls, and shapes that GEMM cannot serve, quantize X to FP8 in 1x128 groups
    and run gemm_a8w8_blockscale_bpreshuffle, whose tuned CSV picks the kernel.
    """
    X = X.contiguous()
    M, K = X.shape
    N, KP = WQ.shape
    if M == 0:
        return torch.empty((0, N), dtype=dtype, device=X.device)
    if M <= _a16w8_blockscale_max_m() and X.dtype == dtype == dtypes.bf16:
        a16w8 = _a16w8_blockscale_gfx942()
        config = a16w8 and a16w8.usable_config(M, N, K, KP, X.device.index)
        if config:
            return a16w8.run_gemm_a16w8_blockscale(X, WQ, w_scale, config=config)
    if KP != K:
        X = F.pad(X, (0, KP - K))
    # transpose_scale writes the [M, KP / 128] scales as the [KP / 128, M] bytes
    # the preshuffled-B kernels read.
    xq, x_scale = per_group_quant_hip(
        X, quant_dtype=dtypes.fp8, group_size=128, transpose_scale=True
    )
    return gemm_a8w8_blockscale_bpreshuffle(xq, WQ, x_scale, w_scale, dtype)
