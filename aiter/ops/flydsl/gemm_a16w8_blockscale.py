# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of the gfx942 small-M A16W8 blockscale GEMM
(kernels/gemm_a16w8_blockscale_gfx942.py): Out = X @ dequant(WQ).T with BF16 X and
the 128x128 block-scaled FP8 weight of the gfx942 blockscale GEMM
(``shuffle_weight(.., (16, 16))`` E4M3FNUZ bytes [N, KP], FP32 [ceil(N/128), KP/128]).
"""

import functools
import os
import re

import torch
from torch import Tensor

from .kernels.gemm_a16w8_blockscale_gfx942 import config_ok

_FP8_STORAGE = (torch.float8_e4m3fnuz, torch.int8, torch.uint8)

# The tuned configurations live in aiter/configs/a16w8_blockscale_tuned_gemm.csv
# (AITER_CONFIG_GEMM_A16W8_BLOCKSCALE; tuner:
# csrc/gemm_a16w8_blockscale/gemm_a16w8_blockscale_tune.py), one row per
# (gfx, cu_num, M, N, K) with the configuration in kernelName. A row serves M
# from just past the next smaller tuned M of its shape up to its own M: rows at
# M = 4 and 16 serve M <= 4 and 5..16. M past the last row and untuned shapes
# use ``default_config``.
_KERNEL_NAME = re.compile(
    r"flydsl_a16w8_blockscale_n(\d+)m(\d+)_kw(\d+)_d(\d+)_sk(\d+)_ng(\d+)"
)


def kernel_name(config: tuple) -> str:
    """The tuned-CSV kernelName of (N_TILE, M_TILE, KW, D[, SK[, NG]])."""
    n_tile, m_tile, kw, d, sk, ng = (*config, 1, 1)[:6]
    return f"flydsl_a16w8_blockscale_n{n_tile}m{m_tile}_kw{kw}_d{d}_sk{sk}_ng{ng}"


def parse_kernel_name(name: str) -> tuple | None:
    """(N_TILE, M_TILE, KW, D, SK, NG) of a ``kernel_name``, else None."""
    match = _KERNEL_NAME.fullmatch(name.strip())
    return None if match is None else tuple(int(v) for v in match.groups())


@functools.lru_cache(maxsize=1)
def _tuned_file() -> str:
    from aiter.jit.core import AITER_CONFIGS

    return AITER_CONFIGS.AITER_CONFIG_GEMM_A16W8_BLOCKSCALE_FILE


@functools.lru_cache(maxsize=4)
def _tuned_rows(tuned_file: str) -> dict:
    """(gfx, cu_num, N, K) -> ((M, config), ...) in increasing M."""
    import pandas as pd

    if not os.path.exists(tuned_file):
        return {}
    rows = {}
    for row in pd.read_csv(tuned_file).itertuples(index=False):
        config = parse_kernel_name(str(row.kernelName))
        if config is None:
            raise ValueError(f"{tuned_file}: unknown kernelName {row.kernelName}")
        key = (str(row.gfx), int(row.cu_num), int(row.N), int(row.K))
        rows.setdefault(key, []).append((int(row.M), config))
    return {key: tuple(sorted(shape_rows)) for key, shape_rows in rows.items()}


def clear_config_cache() -> None:
    """Re-read the tuned CSV (after the tuner rewrote it or the env changed)."""
    _tuned_file.cache_clear()
    _tuned_rows.cache_clear()
    select_config.cache_clear()


def default_config(M: int, N: int, KP: int, cu_num: int) -> tuple:
    """(N_TILE, M_TILE, KW, D) of an untuned shape: 4- and 8-row M tiles up to
    M = 8, else 16-row (32-row above M = 32 once 32 x 16 tiles outnumber the CUs;
    extra M tiles re-read the weights from L2); the widest N tile (32 at most up
    to M = 16) with workgroups for half the CUs; 4 waves; 6 windows in flight per
    wave with 16-row M tiles below 64-row N tiles, else 2, within ~160 VGPRs of
    loaded operands (4 per 16 weight rows, 8 per 16 X rows, 4 for a 4/8-row
    tile)."""
    m_tile = 4 if M <= 4 else 8 if M <= 8 else 16
    if M > 32 and -(-N // 32) * -(-M // 16) > cu_num:
        m_tile = 32
    m_tiles = -(-M // m_tile)
    n_tile = 16
    for cand in (64, 32) if M > 16 else (32,):
        if -(-N // cand) * m_tiles >= cu_num // 2:
            n_tile = cand
            break
    d = 5 if m_tile <= 16 and n_tile < 64 else 1
    while d > 0 and (d + 1) * (4 * n_tile // 16 + max(4, 8 * m_tile // 16)) > 160:
        d -= 2
    return n_tile, m_tile, 4, d


@functools.lru_cache(maxsize=1024)
def select_config(
    M: int, N: int, K: int, KP: int, cu_num: int, gfx: str = "gfx942"
) -> tuple:
    """The tuned (N_TILE, M_TILE, KW, D, SK, NG) of (N, K) and M on this gfx and
    CU count (the row of the smallest tuned M >= M), else ``default_config``."""
    for bound, config in _tuned_rows(_tuned_file()).get((gfx, cu_num, N, K), ()):
        if M <= bound:
            return config
    return default_config(M, N, KP, cu_num)


@functools.cache
def _device_arch(device_index: int) -> tuple:
    """(cu_num, gfx) of a device."""
    props = torch.cuda.get_device_properties(device_index)
    return props.multi_processor_count, props.gcnArchName.split(":")[0]


def usable_config(M: int, N: int, K: int, KP: int, device_index: int) -> tuple | None:
    """The configuration ``run_gemm_a16w8_blockscale`` would run on this device, or
    None off gfx942 and for a shape it cannot serve."""
    cu_num, gfx = _device_arch(device_index)
    if gfx != "gfx942":
        return None
    config = select_config(M, N, K, KP, cu_num, gfx)
    return config if config_ok(N, K, KP, *config) else None


@functools.lru_cache(maxsize=1024)
def _compile(N, K, KP, n_tile, m_tile, kw, d, device_index, sk=1, ng=1):
    from .kernels.gemm_a16w8_blockscale_gfx942 import (
        compile_gemm_a16w8_blockscale_gfx942,
    )

    return compile_gemm_a16w8_blockscale_gfx942(
        N=N, K=K, KP=KP, N_TILE=n_tile, M_TILE=m_tile, KW=kw, D=d, SK=sk, NG=ng
    )


# (device, stream, N, N_TILE, M_TILE, SK) -> (FP32 partials, int32 counters).
_WORKSPACES = {}


def split_k_buffers(N: int, n_tile: int, m_tile: int, sk: int, M: int, device):
    """The split-K partials and counters of this stream (the counters start at
    zero and every launch leaves them at zero), sized for at least 64 rows.
    Allocated outside any graph capture: run the GEMM once on the capture
    stream before capturing it."""
    from aiter.utility.graph_alloc import persistent_alloc

    from .kernels.gemm_a16w8_blockscale_gfx942 import split_k_workspace

    stream = torch.cuda.current_stream(device).cuda_stream
    key = (device.index, stream, N, n_tile, m_tile, sk)
    work, counters = _WORKSPACES.get(key, (None, None))
    parts, groups = split_k_workspace(N, n_tile, m_tile, sk, M)
    if work is None or work.numel() < parts:
        parts, groups = split_k_workspace(N, n_tile, m_tile, sk, max(M, 64))
        with persistent_alloc(device):
            work = torch.empty(parts, dtype=torch.float32, device=device)
            counters = torch.zeros(groups, dtype=torch.int32, device=device)
        _WORKSPACES[key] = (work, counters)
    return work, counters


def run_gemm_a16w8_blockscale(
    X: Tensor,
    WQ: Tensor,
    w_scale: Tensor,
    Out: Tensor | None = None,
    config: tuple | None = None,
) -> Tensor:
    """Out[M, N] = X[M, K] @ dequant(WQ, w_scale)[N, :K].T in BF16.

    X: BF16 [M, K] contiguous. WQ: shuffle_weight(.., (16, 16)) E4M3FNUZ (or
    int8 / uint8 storage) [N, KP], KP = K rounded up to 128 with zero columns
    past K. w_scale: FP32 [ceil(N / 128), KP / 128]. config: (N_TILE, M_TILE,
    KW, D[, SK[, NG]]), default ``select_config``; SK > 1 splits K over SK
    workgroups (see ``split_k_buffers``), NG > 1 the N tile over NG wave groups.
    """
    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    if X.dtype != torch.bfloat16 or X.ndim != 2 or not X.is_contiguous():
        raise ValueError("X must be a contiguous 2-D BF16 tensor")
    if WQ.dtype not in _FP8_STORAGE or WQ.ndim != 2 or not WQ.is_contiguous():
        raise ValueError("WQ must be contiguous 2-D E4M3FNUZ (or int8/uint8) bytes")
    M, K = X.shape
    N, KP = WQ.shape
    if w_scale.dtype != torch.float32 or tuple(w_scale.shape) != (
        -(-N // 128),
        KP // 128,
    ):
        raise ValueError("w_scale must be FP32 [ceil(N / 128), KP / 128]")
    if Out is None:
        Out = torch.empty((M, N), dtype=torch.bfloat16, device=X.device)
    elif Out.dtype != torch.bfloat16 or tuple(Out.shape) != (M, N):
        raise ValueError("Out must be BF16 [M, N]")
    elif not Out.is_contiguous():
        raise ValueError("Out must be contiguous")
    if M == 0:
        return Out
    if config is None:
        config = select_config(M, N, K, KP, *_device_arch(X.device.index))
    if not config_ok(N, K, KP, *config):
        raise ValueError(f"unsupported configuration {config} for N={N} K={K} KP={KP}")
    n_tile, m_tile, kw, d, sk, ng = (*config, 1, 1)[:6]
    split = ()
    if sk > 1:
        split = split_k_buffers(N, n_tile, m_tile, sk, M, X.device)
    with torch.cuda.device(X.device):
        _run_compiled(
            _compile(N, K, KP, n_tile, m_tile, kw, d, X.device.index, sk, ng),
            X,
            WQ.view(torch.int8),
            Out,
            w_scale.contiguous().view(-1),
            *split,
            M,
            current_stream_arg(X.device),
        )
    return Out
