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
X rows, D windows ahead of the MFMAs. A window then

  - converts its 16 FP8 bytes per lane to BF16 with v_cvt_pk_f32_fp8 and
    v_perm_b32 (exact: an E4M3 value has 4 significant bits),
  - sums 4 v_mfma_f32_16x16x16_bf16 per 16x16 tile from zero (WQ in the A
    operand, X in the B operand: D[n][m]),
  - folds the sum into the accumulator at the window's block scale (one FMA per
    element; a 64-K window lies in one 128-K scale block).

The waves park their accumulators in LDS; tile t is summed (in wave order) and
stored by wave t % KW, rounded to BF16 to nearest even, 4 columns a lane.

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
# A voffset past every buffer's num_records: the load reads 0, the store is dropped.
OOB = -(2**31)
N_TILES = (16, 32, 64, 128)
M_TILES = (16, 32, 48, 64)
# The K-wave reduce gets its own LDS (no barrier between the last X slot reads
# and the parking) while X slots + reduce slots fit in this, two workgroups a CU.
SEPARATE_REDUCE_BYTES = 32 * 1024


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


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


def _lds_bytes(N_TILE, M_TILE, KW):
    """(X slots, K-wave reduce slots) in bytes: a 2 KiB X slot per wave and 16-row
    X block, (KW - 1) parked 1 KiB tiles per 16x16 output tile."""
    tiles = (N_TILE // 16) * (M_TILE // 16)
    return KW * (M_TILE // 16) * 2048, (KW - 1) * tiles * 1024


def config_ok(N, K, KP, N_TILE, M_TILE, KW, D):
    """Static constraints of a configuration."""
    if N_TILE not in N_TILES or M_TILE not in M_TILES or KW not in (1, 2, 4, 8, 16):
        return False
    if D < 0 or N % 16 or KP % 128 or K % 16 or not 0 <= KP - K < 128:
        return False
    # A wave's block scales sit one per lane.
    if ceildiv(KP // 64, KW) > 64:
        return False
    return max(_lds_bytes(N_TILE, M_TILE, KW)) <= 64 * 1024


def kernel_name(N, K, KP, N_TILE, M_TILE, KW, D):
    return (
        f"gemm_a16w8_blockscale_gfx942_n{N}_k{K}_kp{KP}_{N_TILE}x{M_TILE}_kw{KW}_d{D}"
    )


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
    stamps=False,
    cache=(W_CACHE_MOD, X_CACHE_MOD, OUT_CACHE_MOD),
):
    """Launcher ``launch(X, WQ, Out, w_scale, M, stream)`` for one (N, K, KP) and
    configuration: X [M, K] BF16, WQ the shuffled FP8 bytes [N, KP], Out [M, N]
    BF16, w_scale FP32 [ceil(N / 128), KP / 128], all contiguous. Grid:
    ceil(N / N_TILE) (rounded up to 8 when M > M_TILE) * ceil(M / M_TILE)
    workgroups of 64 * KW threads. cache: the
    (weight load, X load, Out store) cache policy bits.

    stamps (benchmarks): ``launch(X, WQ, Out, w_scale, stamps, M, stream)``, where
    workgroup b writes s_memrealtime at its start and after its stores complete to
    the int64 stamps[2 b], stamps[2 b + 1]."""
    assert config_ok(N, K, KP, N_TILE, M_TILE, KW, D), (N, K, KP, N_TILE, M_TILE, KW, D)
    W_CACHE, X_CACHE, OUT_CACHE = cache
    B_H = N_TILE // 16  # 16-row weight groups of the tile
    A_V = M_TILE // 16  # 16-row X blocks of the tile
    TILES = B_H * A_V  # 16x16 output tiles of a wave
    WIN = KP // 64  # 64-K windows
    STEPS = ceildiv(WIN, KW)  # windows per wave
    KB = KP // 128  # scale blocks per scale row
    NT = ceildiv(N, N_TILE)
    # Grid x: the N tiles, rounded up to 8 with several M tiles (grid y), so the M
    # tiles of an N tile share an XCD under round-robin dispatch and read the
    # weights from memory once (into its L2).
    NT_GRID = ceildiv(NT, 8) * 8

    def n_stride(M):
        if NT_GRID == NT:
            return NT
        return (M > M_TILE).select(NT_GRID, NT)

    STAGE_DWORDS = A_V * 512  # a wave's X slot
    stage_bytes, reduce_bytes = _lds_bytes(N_TILE, M_TILE, KW)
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
        buf: fx.Array[fx.Int32, LDS_DWORDS, 16]

    @flyc.jit
    def gemm_body(
        argX: fx.Tensor,
        argW: fx.Tensor,
        argOut: fx.Tensor,
        argWS: fx.Tensor,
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
        n_tile = fx.Int32(fx.block_idx.x)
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

        # Lane l of a window: weight row l % 16 of each 16-row group, K bytes
        # 16 * (l // 16) .. +16 of the window (shuffle_weight's 1 KiB block),
        # which the MFMA operand takes as is.
        w_voff = [b * (16 * KP) + lane * 16 for b in range_constexpr(B_H)]
        # X is loaded row-coalesced and transposed through LDS: loaded in the
        # MFMA layout, each quad of lanes would touch four rows (4x the TA
        # cycles of a whole-line quad). Load h, lane l: row l // 4, 16-byte
        # chunk 2 * (l % 4) + h of the window's 128 bytes; LDS chunk c of row r
        # sits at c ^ (r % 8), conflict free for these writes and the reads.
        x_row = lane // 4
        x_chunk = [2 * (lane % 4) + h for h in range_constexpr(2)]
        x_voff = [
            [(a * 16 + x_row) * (K * 2) + x_chunk[h] * 16 for h in range_constexpr(2)]
            for a in range_constexpr(A_V)
        ]
        stage = lds.buf.ptr + wave * STAGE_DWORDS
        stage_wr = [
            x_row * 32 + (x_chunk[h] ^ (x_row % 8)) * 4 for h in range_constexpr(2)
        ]
        # MFMA operand of lane l: row l % 16, K 16 * (l // 16) .. +16, chunks
        # 2 * (l // 16) and 2 * (l // 16) + 1.
        stage_rd = [
            l16 * 32 + ((2 * q16 + h) ^ (l16 % 8)) * 4 for h in range_constexpr(2)
        ]

        def window(s):
            return wave + s * KW

        def load_window(s):
            g = window(s)
            # Some waves have no window in the last step, or windows past K.
            past_kp = (s + 1) * KW > WIN
            past_k = (s + 1) * KW * 64 > K
            w_ops = []
            for b in range_constexpr(B_H):
                voff = w_voff[b]
                if const_expr(past_kp):
                    voff = (g < WIN).select(voff, OOB)
                w_ops.append(_load_x4(w_rsrc, voff, g * 1024, W_CACHE))
            x_ops = []
            for a in range_constexpr(A_V):
                for h in range_constexpr(2):
                    voff = x_voff[a][h]
                    if const_expr(past_k):
                        voff = (g * 64 + x_chunk[h] * 8 < K).select(voff, OOB)
                    x_ops.append(_load_x4(x_rsrc, voff, g * 128, X_CACHE))
            return w_ops, x_ops

        # The wave's block scales in one VMEM load, lane j holding step j's
        # (lanes past the last step read zero); step s takes lane s with
        # v_readlane. Scalar loads would share lgkmcnt with the LDS transposes,
        # whose waits would then wait for them (out-of-order SMEM: lgkmcnt(0)).
        # Window g lies in scale block g // 2; a window past KP reads zeros, so
        # any in-range scale works for it.
        scale_kb = (lane * KW + wave) // 2
        if const_expr(STEPS * KW > WIN):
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

        def lds_vec(dwords):
            return fx.make_view(stage + dwords, fx.make_layout(4, 1))

        def transpose_x(x_ops):
            """Row-coalesced X of a window -> its MFMA operands, through the
            wave's LDS slot (a wave's LDS accesses complete in order)."""
            for a in range_constexpr(A_V):
                for h in range_constexpr(2):
                    lds_vec(a * 512 + stage_wr[h]).store(x_ops[2 * a + h])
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

        def prepare(w_ops, x_ops):
            """The MFMA operands of a window: X through LDS, WQ dequantized."""
            return transpose_x(x_ops), [dequant(w_ops[b]) for b in range_constexpr(B_H)]

        def mma_window(ops, scale, acc):
            x_bf16, w_bf16 = ops
            out = []
            for b in range_constexpr(B_H):
                for a in range_constexpr(A_V):
                    part = Vec.filled(4, 0.0, fx.Float32)
                    for t in range_constexpr(4):
                        part = Vec(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                T.f32x4, [w_bf16[b][t], x_bf16[a][t], part, 0, 0, 0]
                            )
                        )
                    old = acc[b * A_V + a]
                    out.append(
                        Vec.from_elements(
                            [
                                fx.fma(part[e], scale, old[e])
                                for e in range_constexpr(4)
                            ],
                            fx.Float32,
                        )
                    )
            return out

        ### Main loop, unrolled and software-pipelined: step s issues window
        ### s + D + 1, prepares window s + 1's operands (the LDS round trip and
        ### the dequant VALU) and runs window s's MFMAs, prepared a step earlier.
        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TILES)]
        queue = [None] * STEPS
        for s in range_constexpr(min(D + 1, STEPS)):
            queue[s] = load_window(s)
        ops = prepare(*queue[0])
        queue[0] = None
        for s in range_constexpr(STEPS):
            rocdl.sched_barrier(0)
            if const_expr(s + D + 1 < STEPS):
                queue[s + D + 1] = load_window(s + D + 1)
            next_ops = None
            if const_expr(s + 1 < STEPS):
                next_ops = prepare(*queue[s + 1])
                queue[s + 1] = None
            acc = mma_window(ops, load_scale(s), acc)
            ops = next_ops

        ### Store: rows past M fall outside Out's range, columns past N get OOB.
        def store_tile(t, value):
            b, a = divmod(t, A_V)
            col = n_base + b * 16 + q16 * 4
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

        if const_expr(KW == 1):
            for t in range_constexpr(TILES):
                store_tile(t, acc[t])
        else:

            def slot(t, w):
                # Where wave w parks tile t (w is not its owner t % KW).
                owner = t % KW
                index = w if w < owner else w - 1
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
            for w in range_constexpr(KW):
                if wave == w:
                    for t in range_constexpr(TILES):
                        if const_expr(t % KW != w):
                            slot(t, w).store(acc[t].bitcast(fx.Int32))
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            for w in range_constexpr(KW):
                if wave == w:
                    owned = [t for t in range_constexpr(TILES) if t % KW == w]
                    # All the parked partials in flight before the first add.
                    parts = [
                        [
                            (
                                acc[t]
                                if w2 == w
                                else Vec(slot(t, w2).load()).bitcast(fx.Float32)
                            )
                            for w2 in range_constexpr(KW)
                        ]
                        for t in owned
                    ]
                    for t, tile_parts in zip(owned, parts):
                        total = tile_parts[0]
                        for part in tile_parts[1:]:
                            total = total + part
                        store_tile(t, total)

        if const_expr(stamps):
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.s_barrier()
            t_end = _realtime()
            if tid == 0:
                bid = m_tile * fx.Int32(fx.grid_dim.x) + n_tile
                block = fx.add_offset(fx.get_iter(argStamps), fx.Int64(bid) * 2)
                out = fx.make_view(block, fx.make_layout(2, 1))
                out[0] = t_start
                out[1] = t_end

    name = kernel_name(N, K, KP, N_TILE, M_TILE, KW, D)
    if tuple(cache) != (W_CACHE_MOD, X_CACHE_MOD, OUT_CACHE_MOD):
        name += "_cache" + "_".join(map(str, cache))
    name += "_stamps" if stamps else ""

    if stamps:

        @flyc.kernel(name=name, known_block_size=[64 * KW, 1, 1])
        def gemm_kernel_stamps(
            argX: fx.Tensor,
            argW: fx.Tensor,
            argOut: fx.Tensor,
            argWS: fx.Tensor,
            argStamps: fx.Tensor,
            M: fx.Int32,
        ):
            gemm_body(argX, argW, argOut, argWS, argStamps, M)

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
                grid=(n_stride(M), ceildiv(M, M_TILE), 1),
                block=(64 * KW, 1, 1),
                stream=stream,
            )

        return launch_stamps

    @flyc.kernel(name=name, known_block_size=[64 * KW, 1, 1])
    def gemm_kernel(
        argX: fx.Tensor,
        argW: fx.Tensor,
        argOut: fx.Tensor,
        argWS: fx.Tensor,
        M: fx.Int32,
    ):
        # No stamps: Out stands in for the unused stamps tensor.
        gemm_body(argX, argW, argOut, argWS, argOut, M)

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
            grid=(n_stride(M), ceildiv(M, M_TILE), 1),
            block=(64 * KW, 1, 1),
            stream=stream,
        )

    return launch
