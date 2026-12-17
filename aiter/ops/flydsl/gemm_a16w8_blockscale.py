# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of the gfx942 small-M A16W8 blockscale GEMM
(kernels/gemm_a16w8_blockscale_gfx942.py): Out = X @ dequant(WQ).T with BF16 X and
the 128x128 block-scaled FP8 weight of the gfx942 blockscale GEMM
(``shuffle_weight(.., (16, 16))`` E4M3FNUZ bytes [N, KP], FP32 [ceil(N/128), KP/128]).
"""

import functools

import torch
from torch import Tensor

from .kernels.gemm_a16w8_blockscale_gfx942 import config_ok

_FP8_STORAGE = (torch.float8_e4m3fnuz, torch.int8, torch.uint8)

# (N_TILE, M_TILE, KW, D[, SK[, NG]]) tuned on MI300X (304 CUs) for the
# DeepSeek-V4.1-Flash TP4 / TP8 decode shapes: cu_num -> (N, K) -> ((largest M,
# config), ...), the first row whose M bound covers M. Best of a sweep, re-timed:
# cold weights (each launch reads its own copy), workgroup timestamps and
# per-launch time in CUDA-graph replays. An M tile under M re-reads the weights
# from L2 only while the grid fits the CUs at once (not engram: M tile >= M).
TUNED_CONFIGS = {
    304: {
        (576, 5120): (  # shared expert w13, TP8
            (16, (16, 4, 8, 3)),
            (64, (16, 16, 4, 5)),
        ),
        (1152, 5120): (  # shared expert w13, TP4
            (8, (16, 4, 8, 3)),
            (16, (16, 8, 8, 3)),
            (64, (16, 16, 4, 5)),
        ),
        (1792, 5120): (  # wqkv_a
            (8, (16, 4, 8, 3)),
            (16, (16, 8, 4, 5)),
            (32, (16, 16, 8, 1)),
            (64, (32, 16, 4, 3)),
        ),
        (4096, 1280): (  # wq_b TP8, indexer wq_b
            (4, (16, 4, 4, 3)),
            (8, (16, 8, 4, 3)),
            (16, (16, 16, 4, 3)),
            (32, (32, 16, 4, 3)),
            (64, (32, 32, 4, 1)),
        ),
        (5120, 288): (  # shared expert w2, TP8
            (4, (16, 4, 4, 5)),
            (8, (16, 8, 4, 5)),
            (16, (32, 16, 2, 3)),
            (32, (16, 16, 2, 3)),
            (64, (64, 32, 1, 3, 1, 4)),
        ),
        (5120, 576): (  # shared expert w2, TP4
            (4, (32, 4, 4, 3)),
            (8, (32, 8, 4, 5)),
            (16, (32, 16, 4, 3)),
            (32, (64, 16, 2, 3, 1, 2)),
            (64, (64, 32, 1, 3, 1, 4)),
        ),
        (5120, 1024): (  # wo_b, TP8
            (4, (32, 4, 8, 3)),
            (8, (32, 8, 8, 3)),
            (16, (32, 16, 4, 1)),
            (32, (64, 16, 4, 1)),
            (64, (64, 32, 2, 3, 1, 4)),
        ),
        (5120, 2048): (  # wo_b, TP4
            (4, (32, 4, 4, 3)),
            (8, (32, 8, 4, 3)),
            (16, (32, 16, 8, 1)),
            (32, (64, 16, 4, 1)),
            (64, (64, 32, 4, 1)),
        ),
        (8192, 1280): (  # wq_b, TP4
            (8, (16, 16, 4, 1)),
            (16, (32, 16, 2, 5)),
            (32, (32, 32, 4, 1)),
            (64, (64, 32, 4, 1)),
        ),
        (25600, 6144): (  # engram wkv
            (8, (32, 8, 8, 3)),
            (16, (32, 16, 4, 3)),
            (32, (128, 32, 4, 1, 1, 2)),
            (64, (128, 64, 2, 1, 1, 4)),
        ),
    },
}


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


def select_config(M: int, N: int, K: int, KP: int, cu_num: int) -> tuple:
    """The tuned (N_TILE, M_TILE, KW, D[, SK[, NG]]) of (N, K) and M on this CU
    count, else ``default_config``."""
    for bound, config in TUNED_CONFIGS.get(cu_num, {}).get((N, K), ()):
        if M <= bound:
            return config
    return default_config(M, N, KP, cu_num)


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
        cu_num = torch.cuda.get_device_properties(X.device).multi_processor_count
        config = select_config(M, N, K, KP, cu_num)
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
