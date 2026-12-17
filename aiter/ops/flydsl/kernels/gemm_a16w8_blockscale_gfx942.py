# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 small-M GEMM: Out[M, N] = X[M, K] @ dequant(WQ)[N, K]^T with BF16 X and Out.

WQ is the 128x128 block-scaled FP8 weight of aiter's gfx942 blockscale GEMMs
(gemm_a8w8_blockscale_8wave_gfx942.py): E4M3FNUZ bytes [N, KP] in
``shuffle_weight(.., (16, 16))`` order and FP32 scales [ceil(N / 128), KP / 128],
KP = K rounded up to 128 (columns K..KP of WQ are zero). X is not quantized: the
weights are dequantized to BF16 in registers and multiplied by BF16 MFMA, so a
decode step needs no activation-quant launch, and every product is exact.

A workgroup of KW waves owns an N_TILE x M_TILE output tile (N_TILE <= 128 rows of
one scale row) for the whole K. The 64-K windows of K are dealt round-robin to the
waves (wave w takes windows w, w + KW, ...; the pyhip split-K order), so a
workgroup step reads KW KiB of each 16-row weight group in one contiguous run. Per
window a wave issues one buffer_load_dwordx4 (non-temporal) per 16 weight rows,
1 KiB of the shuffled layout straight into the MFMA operand lanes, and two per 16
X rows (one for a 4- or 8-row M tile), D windows ahead of the MFMAs. A window then

  - converts its 16 FP8 bytes per lane to BF16 with v_cvt_pk_f32_fp8 and
    v_perm_b32 (exact: an E4M3 value has 4 significant bits),
  - sums 4 v_mfma_f32_16x16x16_bf16 per 16x16 tile from zero (WQ in the A
    operand, X in the B operand: D[n][m]),
  - folds the sum into the accumulator at the window's block scale (one FMA per
    element; a 64-K window lies in one 128-K scale block), pinned in the window's
    step (see ``_pin``).

The waves park their accumulators in LDS; tile t is summed (in wave order) and
stored by wave t % KW, rounded to BF16 to nearest even, 4 columns a lane.

NG > 1 splits the N tile over NG groups of KW waves sharing each X window through
LDS (larger N tiles: fewer X re-reads per weight byte at M = 32..64). SK > 1
splits K over SK workgroups, the last of which sums the FP32 partials.

Rows past M read zero (outside X's buffer range) and are not stored (outside
Out's); windows past KP and columns past K read zero through an out-of-range
voffset. Needs N % 16 == 0, KP % 128 == 0, K % 16 == 0 and KP - K < 128.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.kernels_common import ceildiv

# Cache policy bits (gfx942: 1 sc0, 2 nt, 16 sc1). Read-once weights: nt (7-18% over
# cached; sc0 / sc1 change nothing). X, re-read by every N tile, stays cached.
W_CACHE_MOD = 2
X_CACHE_MOD = 0
OUT_CACHE_MOD = 0
# Split-K partials: device-scope coherent (sc1), read by another workgroup.
PART_CACHE_MOD = 16
# A voffset past every buffer's num_records: the load reads 0, the store is dropped.
OOB = -(2**31)
N_TILES = (16, 32, 64, 128)
M_TILES = (4, 8, 16, 32, 48, 64)
# The K-wave reduce gets its own LDS (no barrier between the last X slot reads
# and the parking) while X slots + reduce slots fit in this, two workgroups a CU.
SEPARATE_REDUCE_BYTES = 32 * 1024


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _pin(value):
    """An empty side-effecting inline asm that takes and returns a 4 x F32 value
    in VGPRs: the value is computed ahead of the asm, which keeps its place
    among the scheduling barriers. Without it the backend sinks every window's
    scale FMAs below the K loop and keeps all the MFMA partials live (454
    VGPRs, one wave a SIMD, at K = 6144)."""
    return Vec(
        llvm.inline_asm(
            T.vec(4, T.f32), [_raw(value)], "", "=v,0", has_side_effects=True
        )
    )


def _buffer_resource(tensor, num_records_bytes):
    buffer = rocdl.make_buffer_tensor(tensor, num_records_bytes=num_records_bytes)
    return rocdl.get_buffer_rsrc(fx.get_iter(buffer))


def _load_x4(rsrc, voffset, soffset, aux=0):
    """One buffer_load_dwordx4 at byte voffset + soffset."""
    return Vec(
        rocdl.raw_ptr_buffer_load(
            T.i32x4,
            rsrc,
            fx.Int32(voffset).ir_value(),
            fx.Int32(soffset).ir_value(),
            aux,
        )
    )


def _lds_bytes(N_TILE, M_TILE, KW, NG=1):
    """(X slots, K-wave reduce slots) in bytes: a 2 KiB X slot per 16-row X block
    and wave (NG = 1) or, double-buffered, per K group (NG > 1); (KW - 1) parked
    1 KiB tiles per 16x16 output tile."""
    a_v = max(1, M_TILE // 16)
    tiles = (N_TILE // 16) * a_v
    slots = KW if NG == 1 else 2 * KW
    return slots * a_v * 2048, (KW - 1) * tiles * 1024


def config_ok(N, K, KP, N_TILE, M_TILE, KW, D, SK=1, NG=1):
    """Static constraints of a configuration."""
    if N_TILE not in N_TILES or M_TILE not in M_TILES or KW not in (1, 2, 4, 8, 16):
        return False
    if NG not in (1, 2, 4, 8) or N_TILE % (16 * NG) or KW * NG > 16:
        return False
    # NG > 1 deals a window's X loads evenly over the N group's waves.
    if NG > 1 and (max(1, M_TILE // 16) * (2 if M_TILE >= 16 else 1)) % NG:
        return False
    if D < 0 or N % 16 or KP % 128 or K % 16 or not 0 <= KP - K < 128:
        return False
    if not 1 <= SK <= ceildiv(K, 64):
        return False
    # A wave's block scales sit one per lane.
    if ceildiv(ceildiv(ceildiv(K, 64), SK), KW) > 64:
        return False
    return max(_lds_bytes(N_TILE, M_TILE, KW, NG)) <= 64 * 1024 - 16


def kernel_name(N, K, KP, N_TILE, M_TILE, KW, D, SK=1, NG=1):
    sk = f"_sk{SK}" if SK > 1 else ""
    ng = f"_ng{NG}" if NG > 1 else ""
    return f"gemm_a16w8_blockscale_gfx942_n{N}_k{K}_kp{KP}_{N_TILE}x{M_TILE}_kw{KW}_d{D}{sk}{ng}"


def split_k_workspace(N, N_TILE, M_TILE, SK, M):
    """(FP32 partial elements, int32 counters) a split-K launch of M rows needs."""
    nt_grid = ceildiv(ceildiv(N, N_TILE), 8) * 8
    tiles = (N_TILE // 16) * max(1, M_TILE // 16)
    groups = ceildiv(M, M_TILE) * nt_grid
    return groups * SK * tiles * 256, groups


def _realtime():
    """s_memrealtime: the 100 MHz constant clock."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def compile_gemm_a16w8_blockscale_gfx942(
    *,
    N,
    K,
    KP,
    N_TILE,
    M_TILE,
    KW,
    D,
    SK=1,
    NG=1,
    stamps=False,
    cache=(W_CACHE_MOD, X_CACHE_MOD, OUT_CACHE_MOD),
):
    """Launcher ``launch(X, WQ, Out, w_scale, M, stream)`` for one (N, K, KP) and
    configuration: X [M, K] BF16, WQ the shuffled FP8 bytes [N, KP], Out [M, N]
    BF16, w_scale FP32 [ceil(N / 128), KP / 128], all contiguous. Grid:
    ceil(N / N_TILE) (rounded up to 8 when M > M_TILE) * ceil(M / M_TILE)
    workgroups of 64 * KW * NG threads. cache: the
    (weight load, X load, Out store) cache policy bits.

    NG > 1 splits the N tile over NG groups of KW waves, which share each X
    window: its loads are dealt over the group's waves and it is read from a
    double-buffered LDS slot after a workgroup barrier.

    SK > 1 splits K over SK workgroups per output tile (the N tiles rounded up to
    8, times SK, times the M tiles): ``launch(X, WQ, Out, w_scale, work, counters,
    M, stream)`` with the FP32 work and zeroed int32 counters of
    ``split_k_workspace`` (the last workgroup of a tile sums the FP32 partials in
    slice order and puts its counter back to zero).

    stamps (benchmarks): stamps goes before M, and workgroup b writes
    s_memrealtime at its start and after its stores complete to the int64
    stamps[2 b], stamps[2 b + 1]."""
    assert config_ok(N, K, KP, N_TILE, M_TILE, KW, D, SK, NG), (
        N,
        K,
        KP,
        N_TILE,
        M_TILE,
        KW,
        D,
        SK,
        NG,
    )
    W_CACHE, X_CACHE, OUT_CACHE = cache
    B_H = N_TILE // 16 // NG  # 16-row weight groups of a wave
    A_V = max(1, M_TILE // 16)  # 16-row X blocks of the tile
    TILES = B_H * A_V  # 16x16 output tiles of a wave
    # 64-K windows up to K: the zero columns K..KP of the weights are not read.
    WIN = ceildiv(K, 64)
    WPS = ceildiv(WIN, SK)  # windows of a workgroup's K slice
    STEPS = ceildiv(WPS, KW)  # windows per wave
    KB = KP // 128  # scale blocks per scale row
    # X loads per 16-row block and window: 4- and 8-row tiles fill one (8 rows).
    XL = 2 if M_TILE >= 16 else 1
    NT = ceildiv(N, N_TILE)
    # Grid x: the N tiles, rounded up to 8 with several M tiles (grid y), so the M
    # tiles of an N tile share an XCD under round-robin dispatch and read the
    # weights from memory once (into its L2). Split K: the SK workgroups of an N
    # tile share its XCD too (x = 8 (SK slice * NT8 + j) + xcd, N tile 8 j + xcd).
    NT8 = ceildiv(NT, 8)
    NT_GRID = NT8 * 8

    def n_stride(M):
        if SK > 1:
            return NT_GRID * SK
        if NT_GRID == NT:
            return NT
        return (M > M_TILE).select(NT_GRID, NT)

    STAGE_DWORDS = A_V * 512  # an X slot
    stage_bytes, reduce_bytes = _lds_bytes(N_TILE, M_TILE, KW, NG)
    SEPARATE = KW > 1 and stage_bytes + reduce_bytes <= SEPARATE_REDUCE_BYTES
    # The reduce slots follow the X slots, or reuse them after a barrier.
    REDUCE_BASE = stage_bytes // 4 if SEPARATE else 0
    LDS_DWORDS = (
        stage_bytes // 4 + reduce_bytes // 4
        if SEPARATE
        else max(stage_bytes, reduce_bytes) // 4
    )

    @fx.struct
    class LDS:
        # + the split-K counter broadcast
        buf: fx.Array[fx.Int32, LDS_DWORDS + 4, 16]

    @flyc.jit
    def gemm_body(
        argX: fx.Tensor,
        argW: fx.Tensor,
        argOut: fx.Tensor,
        argWS: fx.Tensor,
        argWork: fx.Tensor,
        argCnt: fx.Tensor,
        argStamps: fx.Tensor,
        M: fx.Int32,
    ):
        if const_expr(stamps):
            t_start = _realtime()
            rocdl.sched_barrier(0)
        tid = fx.thread_idx.x
        lane = tid % 64
        l16 = lane % 16
        q16 = lane // 16
        # Wave-uniform in an SGPR: the window offsets below go in soffset.
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tid // 64).ir_value()))
        # K group (window phase) and N group of the wave.
        kgrp = wave % KW if NG > 1 else wave
        ngrp = wave // KW if NG > 1 else 0
        bx = fx.Int32(fx.block_idx.x)
        if const_expr(SK > 1):
            n_tile = bx % 8 + bx // 8 % NT8 * 8
            k_slice = bx // 8 // NT8
            win0 = k_slice * WPS  # the slice's first window
        else:
            n_tile = bx
            win0 = 0
        m_tile = fx.Int32(fx.block_idx.y)
        n_base = n_tile * N_TILE
        m_base = m_tile * M_TILE
        n_left = N - n_base
        n_rows = (n_left < N_TILE).select(n_left, N_TILE)
        m_left = M - m_base
        m_rows = (m_left < M_TILE).select(m_left, M_TILE)
        if const_expr(NT_GRID > NT):
            # Padding workgroup: zero loads, dropped stores (scalar selects, no VALU clamp).
            n_rows = (n_tile < NT).select(n_rows, 0)
            m_rows = (n_tile < NT).select(m_rows, 0)

        # Rebase X, WQ and Out per tile in i64; the buffer ranges zero (or drop)
        # rows past M and N.
        w_iter = fx.add_offset(fx.get_iter(argW), fx.Int64(n_base) * KP)
        w_rsrc = _buffer_resource(
            fx.make_view(w_iter, fx.make_layout(N_TILE * KP, 1)),
            num_records_bytes=n_rows * KP,
        )
        # Lane l of a window: weight row l % 16 of each 16-row group, K bytes
        # 16 * (l // 16) .. +16 of the window (shuffle_weight's 1 KiB block),
        # which the MFMA operand takes as is.
        w_voff = [
            (ngrp * B_H + b) * (16 * KP) + lane * 16 for b in range_constexpr(B_H)
        ]

        def window(s):
            return win0 + kgrp + s * KW

        def in_slice(s, voff):
            # Waves past the slice's windows in its last step, or (the last
            # slice) windows past K.
            if const_expr((s + 1) * KW > WPS):
                voff = (kgrp + s * KW < WPS).select(voff, OOB)
            if const_expr(SK * WPS > WIN):
                voff = (window(s) < WIN).select(voff, OOB)
            return voff

        def load_w(s):
            g = window(s)
            w_ops = []
            for b in range_constexpr(B_H):
                voff = in_slice(s, w_voff[b])
                w_ops.append(_load_x4(w_rsrc, voff, g * 1024, W_CACHE))
            return w_ops

        x_iter = fx.add_offset(fx.get_iter(argX), fx.Int64(m_base) * K)
        x_rsrc = _buffer_resource(
            fx.make_view(x_iter, fx.make_layout(M_TILE * K, 1)),
            num_records_bytes=m_rows * (K * 2),
        )
        out_iter = fx.add_offset(fx.get_iter(argOut), fx.Int64(m_base) * N)
        out_rsrc = _buffer_resource(
            fx.make_view(out_iter, fx.make_layout(M_TILE * N, 1)),
            num_records_bytes=m_rows * (N * 2),
        )
        ws_rsrc = _buffer_resource(argWS, num_records_bytes=ceildiv(N, 128) * KB * 4)

        lds = fx.SharedAllocator().allocate(LDS).peek()

        # X is loaded row-coalesced and transposed through LDS: loaded in the
        # MFMA layout, each quad of lanes would touch four rows (4x the TA
        # cycles of a whole-line quad). 16-row blocks: load h, lane l: row
        # l // 4, 16-byte chunk 2 * (l % 4) + h of the window's 128 bytes;
        # 4- and 8-row tiles: one load, row l // 8, chunk l % 8 (rows 8.. of
        # the slot are never written: they only reach output rows not stored).
        # LDS chunk c of row r sits at c ^ (r % 8), conflict free for these
        # writes and the reads.
        if const_expr(XL == 2):
            x_row = lane // 4
            x_chunk = [2 * (lane % 4) + h for h in range_constexpr(2)]
        else:
            x_row = lane // 8
            x_chunk = [lane % 8]
        x_voff = [
            [(a * 16 + x_row) * (K * 2) + x_chunk[h] * 16 for h in range_constexpr(XL)]
            for a in range_constexpr(A_V)
        ]
        stage_wr = [
            x_row * 32 + (x_chunk[h] ^ (x_row % 8)) * 4 for h in range_constexpr(XL)
        ]
        # MFMA operand of lane l: row l % 16, K 16 * (l // 16) .. +16, chunks
        # 2 * (l // 16) and 2 * (l // 16) + 1.
        stage_rd = [
            l16 * 32 + ((2 * q16 + h) ^ (l16 % 8)) * 4 for h in range_constexpr(2)
        ]
        # NG > 1: the A_V * XL loads of a window, dealt round-robin over the N
        # group's waves (load j of a wave: j * NG + its N group; none past L).
        L = A_V * XL
        XJ = ceildiv(L, NG)

        def stage_of(s):
            if const_expr(NG == 1):
                return lds.buf.ptr + wave * STAGE_DWORDS
            return lds.buf.ptr + (kgrp * 2 + s % 2) * STAGE_DWORDS

        def x_load_slot(j):
            """(16-row block, load h) of the wave's load j, runtime scalars."""
            i = ngrp + j * NG
            return i // XL, i % XL, i < L

        def load_x(s):
            g = window(s)
            # Columns past K (in the last window).
            past_k = K % 64 and (SK > 1 or (s + 1) * KW * 64 > K)
            x_ops = []
            if const_expr(NG == 1):
                for a in range_constexpr(A_V):
                    for h in range_constexpr(XL):
                        voff = in_slice(s, x_voff[a][h])
                        if const_expr(past_k):
                            voff = (g * 64 + x_chunk[h] * 8 < K).select(voff, OOB)
                        x_ops.append(_load_x4(x_rsrc, voff, g * 128, X_CACHE))
                return x_ops
            for j in range_constexpr(XJ):
                a, h, live = x_load_slot(j)
                chunk = 2 * (lane % 4) + h if XL == 2 else lane % 8
                voff = (a * 16 + x_row) * (K * 2) + chunk * 16
                if const_expr(j * NG + NG > L):
                    voff = live.select(voff, OOB)
                voff = in_slice(s, voff)
                if const_expr(past_k):
                    voff = (g * 64 + chunk * 8 < K).select(voff, OOB)
                x_ops.append(_load_x4(x_rsrc, voff, g * 128, X_CACHE))
            return x_ops

        # The wave's block scales in one VMEM load, lane j holding step j's
        # (lanes past the last step read zero); step s takes lane s with
        # v_readlane. Scalar loads would share lgkmcnt with the LDS transposes,
        # whose waits would then wait for them (out-of-order SMEM: lgkmcnt(0)).
        # Window g lies in scale block g // 2; a window past K reads zeros, so
        # any in-range scale works for it.
        scale_kb = (win0 + lane * KW + kgrp) // 2
        if const_expr(SK > 1 or STEPS * KW > WIN):
            scale_kb = (scale_kb < KB).select(scale_kb, KB - 1)
        scale_voff = (n_base // 128 * KB + scale_kb) * 4
        if const_expr(STEPS < 64):
            scale_voff = (lane < STEPS).select(scale_voff, OOB)
        scale_lanes = rocdl.raw_ptr_buffer_load(
            T.i32, ws_rsrc, fx.Int32(scale_voff).ir_value(), fx.Int32(0).ir_value(), 0
        )

        def load_scale(s):
            value = rocdl.readlane(T.i32, scale_lanes, fx.Int32(s).ir_value())
            return fx.Int32(value).bitcast(fx.Float32)

        def bf16_operands(words):
            """8 dwords of BF16 pairs (K 2j, 2j + 1) -> the 4 MFMA operands:
            MFMA t takes K 4t .. 4t + 3 of each lane's 16."""
            return [
                Vec.from_elements([words[2 * t], words[2 * t + 1]], fx.Int32).bitcast(
                    fx.Int16
                )
                for t in range_constexpr(4)
            ]

        def dequant(w_op):
            # FP8 (k, k + 1) -> F32 pair -> the high halves as one BF16 pair.
            words = []
            for i in range_constexpr(4):
                word = _raw(fx.Int32(w_op[i]))
                for high in range_constexpr(2):
                    pair = Vec(rocdl.cvt_pk_f32_fp8(T.f32x2, word, bool(high))).bitcast(
                        fx.Int32
                    )
                    words.append(
                        fx.Int32(
                            rocdl.perm_b32(
                                fx.Int32(pair[1]),
                                fx.Int32(pair[0]),
                                fx.Int32(0x07060302),
                            )
                        )
                    )
            return bf16_operands(words)

        def transpose_x(x_ops, s):
            """Row-coalesced X of window s -> its MFMA operands, through an LDS
            slot: the wave's own (a wave's LDS accesses complete in order) or,
            NG > 1, its K group's, written by the group's waves and read after a
            barrier (double-buffered: the slot written at step s + 2 was last
            read before the barrier of step s + 1)."""
            stage = stage_of(s)

            def lds_vec(dwords):
                return fx.make_view(stage + dwords, fx.make_layout(4, 1))

            if const_expr(NG == 1):
                for a in range_constexpr(A_V):
                    for h in range_constexpr(XL):
                        lds_vec(a * 512 + stage_wr[h]).store(x_ops[XL * a + h])
            else:
                for j in range_constexpr(XJ):
                    a, h, _ = x_load_slot(j)
                    chunk = 2 * (lane % 4) + h if XL == 2 else lane % 8
                    lds_vec(a * 512 + x_row * 32 + (chunk ^ (x_row % 8)) * 4).store(
                        x_ops[j]
                    )
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
            x_bf16 = []
            for a in range_constexpr(A_V):
                halves = [
                    Vec(lds_vec(a * 512 + stage_rd[h]).load())
                    for h in range_constexpr(2)
                ]
                x_bf16.append(
                    bf16_operands(
                        [fx.Int32(halves[j // 4][j % 4]) for j in range_constexpr(8)]
                    )
                )
            return x_bf16

        def prepare(w_ops, x_ops, s):
            """The MFMA operands of window s: X through LDS, WQ dequantized."""
            return transpose_x(x_ops, s), [
                dequant(w_ops[b]) for b in range_constexpr(B_H)
            ]

        def mma_parts(ops):
            """Window s's 16x16 sums from zero (4 MFMAs a tile)."""
            x_bf16, w_bf16 = ops
            parts = []
            for b in range_constexpr(B_H):
                for a in range_constexpr(A_V):
                    part = Vec.filled(4, 0.0, fx.Float32)
                    for t in range_constexpr(4):
                        part = Vec(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                T.f32x4, [w_bf16[b][t], x_bf16[a][t], part, 0, 0, 0]
                            )
                        )
                    parts.append(part)
            return parts

        def fold(parts, scale, acc):
            """acc += parts * the window's block scale (one FMA an element)."""
            return [
                _pin(
                    Vec.from_elements(
                        [fx.fma(part[e], scale, old[e]) for e in range_constexpr(4)],
                        fx.Float32,
                    )
                )
                for part, old in zip(parts, acc)
            ]

        ### Main loop, unrolled and software-pipelined: step s issues window
        ### s + D + 1, prepares window s + 1's operands (the LDS round trip and
        ### the dequant VALU) and runs window s's MFMAs, prepared a step earlier.
        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TILES)]
        w_queue = [None] * STEPS
        x_queue = [None] * STEPS
        for s in range_constexpr(min(D + 1, STEPS)):
            w_queue[s] = load_w(s)
            x_queue[s] = load_x(s)
        ops = prepare(w_queue[0], x_queue[0], 0)
        w_queue[0] = x_queue[0] = None
        for s in range_constexpr(STEPS):
            rocdl.sched_barrier(0)
            if const_expr(s + D + 1 < STEPS):
                w_queue[s + D + 1] = load_w(s + D + 1)
                x_queue[s + D + 1] = load_x(s + D + 1)
            next_ops = None
            if const_expr(s + 1 < STEPS):
                next_ops = prepare(w_queue[s + 1], x_queue[s + 1], s + 1)
                w_queue[s + 1] = x_queue[s + 1] = None
            acc = fold(mma_parts(ops), load_scale(s), acc)
            ops = next_ops

        ### Store: rows past M fall outside Out's range, columns past N get OOB.
        def store_tile(t, value, ng=0):
            b, a = divmod(t, A_V)
            col = n_base + (ng * B_H + b) * 16 + q16 * 4
            voff = (a * 16 + l16) * (N * 2) + col * 2
            if const_expr(N % N_TILE):
                voff = (col < N).select(voff, OOB)
            bits = value.bitcast(fx.Int32)
            # Round to nearest even in integer ops (gfx942 has no
            # v_cvt_pk_bf16_f32), as the blockscale kernel's epilogue.
            rnd = [bits[e] + (0x7FFF + (bits[e] >> 16 & 1)) for e in range_constexpr(4)]
            packed = Vec.from_elements(
                [
                    rnd[p * 2] >> 16 & 0xFFFF | rnd[p * 2 + 1] & -65536
                    for p in range_constexpr(2)
                ],
                fx.Int32,
            )
            rocdl.raw_ptr_buffer_store(
                packed.ir_value(),
                out_rsrc,
                fx.Int32(voff).ir_value(),
                fx.Int32(0).ir_value(),
                aux=ir.IntegerAttr.get(T.i32, OUT_CACHE),
            )

        if const_expr(SK > 1):
            # Partials: [M tile][N tile (NT_GRID)][slice][tile] 16x16 FP32 tiles,
            # lane l's 4 values at 16 l.
            group = m_tile * NT_GRID + n_tile
            WG_TILES = NG * TILES
            work_rsrc = _buffer_resource(
                argWork,
                num_records_bytes=ceildiv(M, M_TILE) * (NT_GRID * SK * WG_TILES * 1024),
            )

            def part_voff(t, ks, ng):
                return (
                    (group * SK + ks) * (WG_TILES * 1024)
                    + (ng * TILES + t) * 1024
                    + lane * 16
                )

            def finish(t, value, ng=0):
                rocdl.raw_ptr_buffer_store(
                    value.bitcast(fx.Int32).ir_value(),
                    work_rsrc,
                    fx.Int32(part_voff(t, k_slice, ng)).ir_value(),
                    fx.Int32(0).ir_value(),
                    aux=ir.IntegerAttr.get(T.i32, PART_CACHE_MOD),
                )

        else:
            finish = store_tile

        # Wave w: K group w % KW, N group w // KW (NG = 1: K group w).
        WAVES = [(w, w % KW, w // KW) for w in range_constexpr(KW * NG)]
        if const_expr(KW == 1):
            for w, _, ng in WAVES:
                if wave == w:
                    for t in range_constexpr(TILES):
                        finish(t, acc[t], ng)
        else:

            def slot(t, kg, ng):
                # Where K group kg of N group ng parks tile t (kg is not its
                # owner t % KW).
                owner = t % KW
                index = ng * (KW - 1) + (kg if kg < owner else kg - 1)
                return fx.make_view(
                    lds.buf.ptr + (REDUCE_BASE + (index * TILES + t) * 256 + lane * 4),
                    fx.make_layout(4, 1),
                )

            if const_expr(not SEPARATE):
                # Every wave is past its last X slot read before any parks.
                rocdl.sched_barrier(0)
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)
            for w, kg, ng in WAVES:
                if wave == w:
                    for t in range_constexpr(TILES):
                        if const_expr(t % KW != kg):
                            slot(t, kg, ng).store(acc[t].bitcast(fx.Int32))
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            for w, kg, ng in WAVES:
                if wave == w:
                    owned = [t for t in range_constexpr(TILES) if t % KW == kg]
                    # All the parked partials in flight before the first add.
                    parts = [
                        [
                            (
                                acc[t]
                                if k2 == kg
                                else Vec(slot(t, k2, ng).load()).bitcast(fx.Float32)
                            )
                            for k2 in range_constexpr(KW)
                        ]
                        for t in owned
                    ]
                    for t, tile_parts in zip(owned, parts):
                        total = tile_parts[0]
                        for part in tile_parts[1:]:
                            total = total + part
                        finish(t, total, ng)

        if const_expr(SK > 1):
            # Every partial of the workgroup complete before its arrival counts;
            # the last of the SK to arrive sums them in slice order.
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            flag = fx.make_view(lds.buf.ptr + LDS_DWORDS, fx.make_layout(1, 1))
            counter = fx.add_offset(fx.get_iter(argCnt), fx.Int64(group))
            if tid == 0:
                flag[0] = fx.atomic_add(counter, fx.Int32(1), syncscope="agent")
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            arrived = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(flag[0]).ir_value()))
            if arrived == SK - 1:
                for w, kg, ng in WAVES:
                    owned = [t for t in range_constexpr(TILES) if t % KW == kg]
                    if const_expr(not owned):
                        continue
                    if wave == w:
                        parts = [
                            [
                                Vec(
                                    rocdl.raw_ptr_buffer_load(
                                        T.i32x4,
                                        work_rsrc,
                                        fx.Int32(part_voff(t, ks, ng)).ir_value(),
                                        fx.Int32(0).ir_value(),
                                        PART_CACHE_MOD,
                                    )
                                ).bitcast(fx.Float32)
                                for ks in range_constexpr(SK)
                            ]
                            for t in owned
                        ]
                        for t, tile_parts in zip(owned, parts):
                            total = tile_parts[0]
                            for part in tile_parts[1:]:
                                total = total + part
                            store_tile(t, total, ng)
                if tid == 0:
                    fx.atomic_add(counter, fx.Int32(-SK), syncscope="agent")

        if const_expr(stamps):
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.s_barrier()
            t_end = _realtime()
            if tid == 0:
                bid = m_tile * fx.Int32(fx.grid_dim.x) + bx
                block = fx.add_offset(fx.get_iter(argStamps), fx.Int64(bid) * 2)
                out = fx.make_view(block, fx.make_layout(2, 1))
                out[0] = t_start
                out[1] = t_end

    name = kernel_name(N, K, KP, N_TILE, M_TILE, KW, D, SK, NG)
    if tuple(cache) != (W_CACHE_MOD, X_CACHE_MOD, OUT_CACHE_MOD):
        name += "_cache" + "_".join(map(str, cache))
    name += "_stamps" if stamps else ""
    block = (64 * KW * NG, 1, 1)

    def grid(M):
        return (n_stride(M), ceildiv(M, M_TILE), 1)

    # Unused tensor arguments of the body: Out stands in.
    if stamps and SK > 1:

        @flyc.kernel(name=name, known_block_size=list(block))
        def gemm_kernel_sk_stamps(
            argX: fx.Tensor,
            argW: fx.Tensor,
            argOut: fx.Tensor,
            argWS: fx.Tensor,
            argWork: fx.Tensor,
            argCnt: fx.Tensor,
            argStamps: fx.Tensor,
            M: fx.Int32,
        ):
            gemm_body(argX, argW, argOut, argWS, argWork, argCnt, argStamps, M)

        @flyc.jit
        def launch_sk_stamps(
            X: fx.Tensor,
            WQ: fx.Tensor,
            Out: fx.Tensor,
            w_scale: fx.Tensor,
            work: fx.Tensor,
            counters: fx.Tensor,
            stamps_out: fx.Tensor,
            M: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            gemm_kernel_sk_stamps(
                X, WQ, Out, w_scale, work, counters, stamps_out, M
            ).launch(grid=grid(M), block=block, stream=stream)

        return launch_sk_stamps

    if SK > 1:

        @flyc.kernel(name=name, known_block_size=list(block))
        def gemm_kernel_sk(
            argX: fx.Tensor,
            argW: fx.Tensor,
            argOut: fx.Tensor,
            argWS: fx.Tensor,
            argWork: fx.Tensor,
            argCnt: fx.Tensor,
            M: fx.Int32,
        ):
            gemm_body(argX, argW, argOut, argWS, argWork, argCnt, argOut, M)

        @flyc.jit
        def launch_sk(
            X: fx.Tensor,
            WQ: fx.Tensor,
            Out: fx.Tensor,
            w_scale: fx.Tensor,
            work: fx.Tensor,
            counters: fx.Tensor,
            M: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            gemm_kernel_sk(X, WQ, Out, w_scale, work, counters, M).launch(
                grid=grid(M), block=block, stream=stream
            )

        return launch_sk

    if stamps:

        @flyc.kernel(name=name, known_block_size=list(block))
        def gemm_kernel_stamps(
            argX: fx.Tensor,
            argW: fx.Tensor,
            argOut: fx.Tensor,
            argWS: fx.Tensor,
            argStamps: fx.Tensor,
            M: fx.Int32,
        ):
            gemm_body(argX, argW, argOut, argWS, argOut, argOut, argStamps, M)

        @flyc.jit
        def launch_stamps(
            X: fx.Tensor,
            WQ: fx.Tensor,
            Out: fx.Tensor,
            w_scale: fx.Tensor,
            stamps_out: fx.Tensor,
            M: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            gemm_kernel_stamps(X, WQ, Out, w_scale, stamps_out, M).launch(
                grid=grid(M), block=block, stream=stream
            )

        return launch_stamps

    @flyc.kernel(name=name, known_block_size=list(block))
    def gemm_kernel(
        argX: fx.Tensor,
        argW: fx.Tensor,
        argOut: fx.Tensor,
        argWS: fx.Tensor,
        M: fx.Int32,
    ):
        gemm_body(argX, argW, argOut, argWS, argOut, argOut, argOut, M)

    @flyc.jit
    def launch(
        X: fx.Tensor,
        WQ: fx.Tensor,
        Out: fx.Tensor,
        w_scale: fx.Tensor,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        gemm_kernel(X, WQ, Out, w_scale, M).launch(
            grid=grid(M), block=block, stream=stream
        )

    return launch
