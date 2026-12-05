# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL GDN prefill chunk-prepare kernel for the BT=64 path.

For each chunk, form the strictly lower-triangular gated KKT matrix ``A`` and
``C = (I + A)^-1``, then produce:

    g_cumsum : [B, H, T]    in-chunk prefix sum of g
    w_bar    : [B, H, T, K] C @ (k * beta * exp(g_cumsum))
    u_bar    : [B, H, T, V] C @ (v * beta)

Inputs are token-major and outputs are head-major. ``g_scale`` controls whether
``g_cumsum`` is published in natural-log or log2 space.

One workgroup of 4 waves per (chunk, head), 12.2 KB of LDS so that 5 fit per CU:
  * KKT stages k one 64-feature half at a time; wave w computes row block w and
    only the blocks on or below the diagonal.
  * A and C live in 11 packed fp32 16x16 slots. Each wave inverts its diagonal
    block; the 6 off-diagonal blocks of C take three levels of 4 products per
    wave, with the reference's MFMA sequence per block.
  * WY is split by output feature block (u_bar or w_bar, 64 features per
    wave, all 64 tokens) with every MFMA operand in registers, so the right-hand
    side is read and the result written as full 128-byte rows, without LDS.
  * gfx942 has no f32 -> bf16 instruction: the RNE runs as integer ops behind
    a NaN probe that replays the reference conversion.
Every output is bit-identical to the reference formulation (one MFMA order per
element, symmetric MFMA operand swaps only).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _mlir_arith
from flydsl._mlir.dialects import scf as _scf
from flydsl.expr import (
    const_expr,
    gpu,
    range_constexpr,
    rocdl,
)
from flydsl.expr.typing import T as _T
from flydsl.runtime.device import get_rocm_arch


def _exp2_f32(x):
    """Evaluate exp2 directly; decay exponents are always non-positive."""
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, x.ir_value()))


# gfx942 has no f32->bf16 instruction and LLVM's RNE expansion spends 5 VALU per
# element, most of it on NaN quieting. The integer RNE below is exact for every
# non-NaN value; a NaN probe per batch replays the reference conversion.
_FAST_BF16 = not get_rocm_arch().startswith("gfx95")
_PACK_HI16_SEL = 0x07060302


def _rne_hi_bits(v):
    """u32 vector whose high halves are the RNE bf16 of ``v`` (non-NaN)."""
    u = v.bitcast(fx.Uint32)
    return u + ((u >> 16) & 1) + 0x7FFF


def _bf16_rne_fast(v):
    """fp32 vector -> bf16 vector, exact for non-NaN; pairs packed by v_perm."""
    r = _rne_hi_bits(v)
    words = [
        rocdl.perm_b32(r[i + 1], r[i], _PACK_HI16_SEL) for i in range(0, v.numel, 2)
    ]
    return fx.Vector.from_elements(words, dtype=fx.Uint32).bitcast(fx.BFloat16)


def _nan_probe(vecs):
    """i1 that is true when any element of the fp32 vectors is NaN (inf*0 and
    inf-inf add harmless false positives)."""
    halves = []
    for v in vecs:
        for i in range(0, v.numel, 4):
            halves.append((v.shuffle(v, [i, i + 1]), v.shuffle(v, [i + 2, i + 3])))
    acc = halves[0][0] + halves[0][1]
    for a, b in halves[1:]:
        acc = fx.fma(a, b, acc)
    return _mlir_arith.cmpf(
        _mlir_arith.CmpFPredicate.UNO, acc[0].ir_value(), acc[1].ir_value()
    )


def _cvt_bf16_exact(vecs, probe=None):
    """fp32 vectors -> bf16 vectors, bit-identical to ``.to(fx.BFloat16)``.
    ``probe`` (default ``vecs``): fp32 vectors whose NaN-freeness implies
    theirs, in contiguous registers so the probe needs no moves."""
    if not _FAST_BF16:
        return [v.to(fx.BFloat16) for v in vecs]
    fast = [_bf16_rne_fast(v) for v in vecs]
    if_op = _scf.IfOp(
        _nan_probe(vecs if probe is None else probe),
        [f.ir_value().type for f in fast],
        has_else=True,
    )
    with ir.InsertionPoint(if_op.then_block):
        _scf.YieldOp([v.to(fx.BFloat16).ir_value() for v in vecs])
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp([f.ir_value() for f in fast])
    return [fx.Vector(r) for r in if_op.results]


def _emit_bf16(vecs, consume, probe=None):
    """``consume`` (stores only) the bf16 conversion of the fp32 vectors; the
    fast path runs unconditionally, NaN lanes replay the reference."""
    if not _FAST_BF16:
        consume([v.to(fx.BFloat16) for v in vecs])
        return
    consume([_bf16_rne_fast(v) for v in vecs])
    if_op = _scf.IfOp(_nan_probe(vecs if probe is None else probe), [], has_else=False)
    with ir.InsertionPoint(if_op.then_block):
        consume([v.to(fx.BFloat16) for v in vecs])
        _scf.YieldOp([])


WARP_SIZE = 64
BLOCK_THREADS = 256


def _load_vec(atom, tile, width, numeric):
    frag = fx.make_rmem_tensor(width, numeric)
    fx.copy(atom, tile, frag)
    return frag.load()


def _store_vec(atom, tile, value, width, numeric):
    frag = fx.make_rmem_tensor(width, numeric)
    frag.store(value)
    fx.copy(atom, frag, tile)


def _mfma_bf16(a_bf16x4, b_bf16x4, c_f32x4):
    """16x16x16 bf16 MFMA, lane l: A[l%16][4(l//16)+i], B[l%16][4(l//16)+i]
    (B indexed (N, K)), C[4(l//16)+i][l%16]."""
    return fx.Vector(
        rocdl.mfma_f32_16x16x16bf16_1k(
            _T.f32x4,
            [a_bf16x4.bitcast(fx.Int16), b_bf16x4.bitcast(fx.Int16), c_f32x4, 0, 0, 0],
        )
    )


def _mfma16_f32(a_f32x4, b_f32x4, c_f32x4):
    """Run a full-K 16x16 fp32 matrix product using 16x16x4 MFMA."""
    frag_a = fx.make_rmem_tensor(1, fx.Float32)
    frag_b = fx.make_rmem_tensor(1, fx.Float32)
    frag_c = fx.make_rmem_tensor(4, fx.Float32)
    frag_c.store(fx.Float32x4(c_f32x4))
    a = fx.Float32x4(a_f32x4)
    b = fx.Float32x4(b_f32x4)
    mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4, fx.Float32))
    for p in range_constexpr(4):
        frag_a[0] = a[p]
        frag_b[0] = b[p]
        fx.gemm(mma, frag_c, frag_a, frag_b, frag_c)
    return fx.Float32x4(frag_c.load())


def _tile16_view(s_t, row_base, col_base, transpose=False):
    layout = fx.get_layout(s_t)
    row_stride = fx.get(fx.get_stride(layout), 0)
    strides = (1, row_stride) if transpose else (row_stride, 1)
    offset = fx.crd2idx((row_base, col_base), layout)
    return fx.make_view(
        fx.get_iter(s_t) + offset,
        fx.make_layout((16, 16), strides),
    )


def _load_fp32_tile_raw(
    s_t, row_base, col_base, thr_copy, copy_atom, transpose=False, negate=False
):
    """Load one fp32 tile without reducing precision."""
    src = _tile16_view(s_t, row_base, col_base, transpose)
    part_src = thr_copy.partition_S(src)
    frag = fx.make_fragment_like(part_src)
    fx.copy(copy_atom, part_src, frag)
    vals = fx.Float32x4(frag.load())
    if negate:
        vals = -vals
    return vals


def _store_fp32_tile(s_t, row_base, col_base, d_f32x4, thr_copy, copy_atom):
    """Store one fp32 tile."""
    dst = _tile16_view(s_t, row_base, col_base)
    part_dst = thr_copy.partition_D(dst)
    frag = fx.make_fragment_like(part_dst)
    frag.store(fx.Float32x4(d_f32x4))
    fx.copy(copy_atom, frag, part_dst)


def _identity_frag(lane):
    """Return the identity fragment for one diagonal block."""
    n = lane % 16
    mb4 = (lane // 16) * 4
    elems = [((mb4 + p) == n).select(1.0, 0.0) for p in range(4)]
    return fx.Float32x4(elems)


def _concat(vecs):
    out = vecs[0]
    for v in vecs[1:]:
        out = out.shuffle(v, list(range(out.numel + v.numel)))
    return out


def _split(vec, width):
    return [
        vec.shuffle(vec, list(range(i, i + width))) for i in range(0, vec.numel, width)
    ]


def _wave_inclusive_scan(val, tid, width, zero):
    csum = val
    s = 1
    while s < width:
        prev = gpu.shuffle(csum, s, width, mode="up")
        csum = csum + (tid >= s).select(prev, zero)
        s <<= 1
    return csum


@functools.lru_cache(maxsize=64)
def compile_gdn_prepare(
    *,
    BT: int = 64,
    K: int = 128,
    V: int = 128,
    is_varlen: bool = False,
    g_scale: float = 1.0,
):
    """Compile the KKT, triangular inverse, and WY preparation kernel.

    ``g_scale`` affects only the published ``g_cumsum``; decay calculations
    remain in the natural-log domain.
    """
    assert BT == 64 and K == 128 and V == 128, "gdn_prepare targets the BT=64 main path"
    LOG2E = 1.4426950408889634

    BK_SUB = 64
    assert V == K == 2 * BK_SUB  # one 64-feature block of u_bar or w_bar per wave
    # k is staged for KKT one 64-feature half at a time, in rows of 17 cells
    # of 4 bf16 (one cell of padding keeps the MFMA operand reads on distinct
    # banks).
    KH_ROW_CELLS = BK_SUB // 4 + 1
    # The fp32 blocks of A / C live in 11 packed 16x16 slots of row stride 17:
    # 0-3 diagonal (A_ii, then C_ii), 4-9 L21 L31 L32 L41 L42 L43 (A blocks,
    # later C blocks), 10 one partial product of the merges.
    ASP = 17
    N_SLOTS = 11
    # Final slot of block (row, col) of C.
    C_SLOT = {
        (0, 0): 0,
        (1, 1): 1,
        (2, 2): 2,
        (3, 3): 3,
        (1, 0): 4,
        (2, 0): 5,
        (3, 0): 7,
        (2, 1): 6,
        (3, 1): 10,
        (3, 2): 8,
    }

    # These fields alias because their lifetimes do not overlap.
    @fx.union
    class _P0:
        s_kh: fx.Array[fx.BFloat16, BT * KH_ROW_CELLS * 4, 16]
        s_A: fx.Array[fx.Float32, N_SLOTS * 16 * ASP, 16]
        # The same slots once C is final: bf16 MFMA A operands, 8 bytes per lane.
        s_Cb: fx.Array[fx.BFloat16, N_SLOTS * 16 * ASP * 2, 16]

    @fx.struct
    class _SharedStorage:
        # g_cumsum (later beta * exp(g_cumsum)) then beta, as one array so the
        # WY scale read is a single view for both wave pairs.
        s_gb: fx.Array[fx.Float32, 2 * BT, 16]
        p0: _P0

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1], name="gdn_prepare_kernel")
    def gdn_prepare_kernel(
        k_t: fx.Tensor,
        v_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        cu_t: fx.Tensor,
        wbar_t: fx.Tensor,
        ubar_t: fx.Tensor,
        gcs_t: fx.Tensor,
        T: fx.Int32,
        H: fx.Int32,
        Hg: fx.Int32,
        hg_magic: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        buf_copy_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        buf_copy_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)

        lane = tid % WARP_SIZE
        # Wave-uniform: readfirstlane keeps warp branches and addresses scalar.
        warp = fx.Int32(rocdl.readfirstlane(_T.i32, (tid // WARP_SIZE).ir_value()))
        warp16 = warp * 16

        # grid = (chunks, H, sequences): no integer division on the device.
        i_t = fx.Int32(gpu.block_id("x"))
        i_h = fx.Int32(gpu.block_id("y"))
        i_b = fx.Int32(gpu.block_id("z"))
        if const_expr(is_varlen):
            cu_g = fx.rocdl.make_buffer_tensor(cu_t)
            bos_src = fx.make_view(fx.get_iter(cu_g) + i_b, fx.make_layout(1, 1))
            nxt_src = fx.make_view(fx.get_iter(cu_g) + i_b + 1, fx.make_layout(1, 1))
            bos_reg = fx.make_fragment_like(bos_src)
            nxt_reg = fx.make_fragment_like(nxt_src)
            fx.copy(buf_copy_i32, bos_src, bos_reg)
            fx.copy(buf_copy_i32, nxt_src, nxt_reg)
            bos = fx.Int32(bos_reg[0])
            nxt = fx.Int32(nxt_reg[0])
            seqlen = nxt - bos
        else:
            bos = i_b * T
            seqlen = T

        # i_h // (H // Hg) as a multiply-shift (hg_magic = ceil(2^16 / rep);
        # exact while i_h * (rep - 1) < 2^16).
        i_hg = (i_h * hg_magic) >> 16
        chunk_start = i_t * BT
        n_chunks = (seqlen + BT - 1) >> 6
        active = i_t < n_chunks

        if active:
            # Bounded views handle ragged final chunks.
            seq_end = bos + seqlen
            lim_gb = (seq_end * H * 4).ir_value()
            lim_k = (seq_end * Hg * K * 2).ir_value()
            lim_v = (seq_end * H * V * 2).ir_value()
            # Head-major output range for this chunk.
            if const_expr(is_varlen):
                hm_row = i_h * T + bos  # B == 1, T == T_flat
                hm_end = i_h * T + seq_end
            else:
                hm_row = (i_b * H + i_h) * T
                hm_end = hm_row + seqlen
            hm_row = hm_row + chunk_start
            lim_gcs = (hm_end * 4).ir_value()
            lim_ub = (hm_end * V * 2).ir_value()
            lim_wb = (hm_end * K * 2).ir_value()
            k_g = fx.rocdl.make_buffer_tensor(k_t, num_records_bytes=lim_k)
            v_g = fx.rocdl.make_buffer_tensor(v_t, num_records_bytes=lim_v)
            g_g = fx.rocdl.make_buffer_tensor(g_t, num_records_bytes=lim_gb)
            beta_g = fx.rocdl.make_buffer_tensor(beta_t, num_records_bytes=lim_gb)
            gcs_g = fx.rocdl.make_buffer_tensor(gcs_t, num_records_bytes=lim_gcs)
            wbar_g = fx.rocdl.make_buffer_tensor(wbar_t, num_records_bytes=lim_wb)
            ubar_g = fx.rocdl.make_buffer_tensor(ubar_t, num_records_bytes=lim_ub)

            lds = fx.SharedAllocator().allocate(_SharedStorage)
            s_g = lds.s_gb.peek().view(fx.make_layout(BT, 1))
            s_beta = fx.make_view(
                fx.get_iter(lds.s_gb.peek().view(fx.make_layout(2 * BT, 1))) + BT,
                fx.make_layout(BT, 1),
            )
            s_gb4 = lds.s_gb.peek().view(fx.make_layout((2 * BT // 4, 4), (4, 1)))
            s_kh4 = lds.p0.s_kh.peek().view(
                fx.make_layout((BT * KH_ROW_CELLS, 4), (4, 1))
            )
            # Slot i is rows 16i .. 16i + 15 of this view.
            SLOT_CELLS = 16 * ASP // 2  # 8-byte cells per slot
            s_Cb4 = lds.p0.s_Cb.peek().view(
                fx.make_layout((N_SLOTS * SLOT_CELLS, 4), (4, 1))
            )
            s_A = lds.p0.s_A.peek().view(fx.make_layout((N_SLOTS * 16, 16), (ASP, 1)))

            base_gb = (bos + chunk_start) * H + i_h
            base_k = ((bos + chunk_start) * Hg + i_hg) * K
            base_v = ((bos + chunk_start) * H + i_h) * V
            base_gcs = hm_row
            base_ub = hm_row * V
            base_wb = hm_row * K
            v_rows = fx.Tensor(
                fx.make_view(
                    fx.get_iter(v_g) + base_v,
                    fx.make_layout((BT, V // 4, 4), (H * V, 4, 1)),
                )
            )
            k_rows = fx.Tensor(
                fx.make_view(
                    fx.get_iter(k_g) + base_k,
                    fx.make_layout((BT, K // 4, 4), (Hg * K, 4, 1)),
                )
            )
            k_rows8 = fx.Tensor(
                fx.make_view(
                    fx.get_iter(k_g) + base_k,
                    fx.make_layout((BT, K // 8, 8), (Hg * K, 8, 1)),
                )
            )
            u_out = fx.Tensor(
                fx.make_view(
                    fx.get_iter(ubar_g) + base_ub,
                    fx.make_layout((BT, V // 4, 4), (V, 4, 1)),
                )
            )
            w_out = fx.Tensor(
                fx.make_view(
                    fx.get_iter(wbar_g) + base_wb,
                    fx.make_layout((BT, K // 4, 4), (K, 4, 1)),
                )
            )
            zero_f = fx.Float32(0.0)
            is_lane = tid < BT

            buf_copy = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
            buf_copy64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
            lds_copy32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
            lds_copy128_f32 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
            lds_copy64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)

            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
            wave_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
            wave_copy_A32 = fx.make_tiled_copy_A(lds_copy32, wave_mma).get_slice(lane)
            wave_copy_B32 = fx.make_tiled_copy_B(lds_copy32, wave_mma).get_slice(lane)
            wave_copy_C32 = fx.make_tiled_copy_C(lds_copy32, wave_mma).get_slice(lane)

            # k: thread owns rows kr, kr + 32 x 8 features at 8 * kc of each half.
            kr = tid >> 3
            kc = tid & 7
            k_half = [
                [
                    _load_vec(
                        buf_copy,
                        fx.slice(k_rows8, (kr + 32 * rr, 8 * hh + kc, None)),
                        8,
                        fx.BFloat16,
                    )
                    for rr in range(2)
                ]
                for hh in range(2)
            ]
            n16 = lane % 16
            mb4 = (lane // 16) * 4
            lane_q = lane >> 4

            def _stage_k_half(hh):
                for rr in range_constexpr(2):
                    for j in range_constexpr(2):
                        _store_vec(
                            lds_copy64,
                            fx.slice(
                                s_kh4,
                                ((kr + 32 * rr) * KH_ROW_CELLS + 2 * kc + j, None),
                            ),
                            k_half[hh][rr].shuffle(
                                k_half[hh][rr], [4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3]
                            ),
                            4,
                            fx.BFloat16,
                        )

            def _kkt_a_ops():
                return [
                    _load_vec(
                        lds_copy64,
                        fx.slice(
                            s_kh4,
                            ((warp16 + n16) * KH_ROW_CELLS + 4 * ek + lane_q, None),
                        ),
                        4,
                        fx.BFloat16,
                    )
                    for ek in range(BK_SUB // 16)
                ]

            def _kkt_tile(a_ops, en, acc):
                for ek in range_constexpr(BK_SUB // 16):
                    b = _load_vec(
                        lds_copy64,
                        fx.slice(
                            s_kh4,
                            ((16 * en + n16) * KH_ROW_CELLS + 4 * ek + lane_q, None),
                        ),
                        4,
                        fx.BFloat16,
                    )
                    acc = _mfma_bf16(a_ops[ek], b, acc)
                return acc

            def _gate(acc, en):
                vals = []
                for p in range_constexpr(4):
                    s = warp16 + mb4 + p
                    r = en * 16 + n16
                    decay = _exp2_f32((s_g[s] - s_g[r]) * LOG2E)
                    vals.append((s > r).select(acc[p] * s_beta[s] * decay, zero_f))
                return fx.Float32x4(vals)

            # g / beta of the chunk land in wave 0 now; its scan runs after its
            # (one-block) first KKT half, off the path to the first barrier.
            gv = zero_f
            bv = zero_f
            if is_lane:
                gi = base_gb + tid * H
                g_src = fx.make_view(fx.get_iter(g_g) + gi, fx.make_layout(1, 1))
                beta_src = fx.make_view(fx.get_iter(beta_g) + gi, fx.make_layout(1, 1))
                g_reg = fx.make_fragment_like(g_src)
                beta_reg = fx.make_fragment_like(beta_src)
                fx.copy(buf_copy_f32, g_src, g_reg)
                fx.copy(buf_copy_f32, beta_src, beta_reg)
                gv = g_reg[0]
                bv = beta_reg[0]

            gc = s_g
            # KKT over two 64-feature halves of k. Blocks above the diagonal
            # (en > warp) are masked to zero by the gate anyway, so they are
            # skipped (warp is wave-uniform: scalar branches).
            zacc = fx.Vector.filled((4,), 0.0, fx.Float32)
            kkt0 = zacc
            kkt1 = zacc
            kkt2 = zacc
            kkt3 = zacc
            _stage_k_half(0)
            gpu.barrier()
            a_ops = _kkt_a_ops()
            kkt0 = _kkt_tile(a_ops, 0, kkt0)
            if warp >= 1:
                kkt1 = _kkt_tile(a_ops, 1, kkt1)
            if warp >= 2:
                kkt2 = _kkt_tile(a_ops, 2, kkt2)
            if warp >= 3:
                kkt3 = _kkt_tile(a_ops, 3, kkt3)
            if is_lane:
                csum = _wave_inclusive_scan(gv, tid, BT, zero_f)
                s_g[tid] = csum
                s_beta[tid] = bv
                out = csum if g_scale == 1.0 else csum * g_scale
                gcs_dst = fx.make_view(
                    fx.get_iter(gcs_g) + base_gcs + tid, fx.make_layout(1, 1)
                )
                gcs_reg = fx.make_fragment_like(gcs_dst)
                gcs_reg[0] = out
                fx.copy(buf_copy_f32, gcs_reg, gcs_dst)
            gpu.barrier()
            _stage_k_half(1)
            gpu.barrier()
            a_ops = _kkt_a_ops()
            kkt0 = _gate(_kkt_tile(a_ops, 0, kkt0), 0)
            if warp >= 1:
                kkt1 = _gate(_kkt_tile(a_ops, 1, kkt1), 1)
            if warp >= 2:
                kkt2 = _gate(_kkt_tile(a_ops, 2, kkt2), 2)
            if warp >= 3:
                kkt3 = _gate(_kkt_tile(a_ops, 3, kkt3), 3)
            kkt = [kkt0, kkt1, kkt2, kkt3]
            # s_A aliases s_kh, so all s_kh reads must complete before storing s_A.
            gpu.barrier()
            # Block (warp, en) of A: diagonal -> slot warp, below -> its L slot.
            _store_fp32_tile(
                s_A,
                16 * (warp == 0).select(0, 4 + (warp * (warp - 1)) // 2),
                0,
                kkt[0],
                wave_copy_C32,
                lds_copy32,
            )
            for en in range_constexpr(1, 4):
                if warp >= en:
                    slot = (warp == en).select(warp, 4 + (warp * (warp - 1)) // 2 + en)
                    _store_fp32_tile(
                        s_A, 16 * slot, 0, kkt[en], wave_copy_C32, lds_copy32
                    )
            gpu.barrier()

            # Replace g_cumsum with the scale for the w_bar right-hand side.
            if is_lane:
                gc_j = gc[tid]
                beta_j = s_beta[tid]
                gc[tid] = beta_j * _exp2_f32(gc_j * LOG2E)

            # Invert each diagonal block with (I+B)(I+B^2)(I+B^4)(I+B^8).
            # Keep the inverse polynomial in fp32. The fp32 MFMA path retains
            # matrix-level parallelism without the unstable bf16 round trips.
            neg_A = _load_fp32_tile_raw(
                s_A, warp16, 0, wave_copy_A32, lds_copy32, negate=True
            )
            I_acc = _identity_frag(lane)
            z4 = fx.Float32x4(0.0)
            neg_A_T = _load_fp32_tile_raw(
                s_A,
                warp16,
                0,
                wave_copy_B32,
                lds_copy32,
                transpose=True,
                negate=True,
            )
            b2 = _mfma16_f32(neg_A, neg_A_T, z4)
            b2t = _mfma16_f32(neg_A_T, neg_A, z4)
            b4 = _mfma16_f32(b2t, b2, z4)
            b4t = _mfma16_f32(b2, b2t, z4)
            C_acc = _mfma16_f32(b4t, b4, I_acc)
            C_acc = _mfma16_f32(b4t, C_acc, C_acc)
            C_acc = _mfma16_f32(b2t, C_acc, C_acc)
            C_acc = _mfma16_f32(neg_A, C_acc, C_acc)
            # C-layout lane (q, n) holds rows 4q + p of column n: clear rows < n.
            C_acc = fx.Float32x4(
                [(mb4 + p < n16).select(zero_f, C_acc[p]) for p in range(4)]
            )
            _store_fp32_tile(s_A, warp16, 0, C_acc, wave_copy_C32, lds_copy32)
            gpu.barrier()

            # WY right-hand side rows, fetched here so the merges hide them: lane
            # (q, n) takes rows 16ek + 4q + i, features 4n .. 4n + 3 of its block.
            is_u = warp < 2
            f4 = (warp & 1) * (BK_SUB // 4) + n16
            rhs = fx.Vector.filled((64,), 0.0, fx.BFloat16)
            if is_u:
                rhs = _concat(
                    [
                        _load_vec(
                            buf_copy64,
                            fx.slice(v_rows, (16 * ek + 4 * lane_q + i, f4, None)),
                            4,
                            fx.BFloat16,
                        )
                        for ek in range(4)
                        for i in range(4)
                    ]
                )
            else:
                rhs = _concat(
                    [
                        _load_vec(
                            buf_copy64,
                            fx.slice(k_rows, (16 * ek + 4 * lane_q + i, f4, None)),
                            4,
                            fx.BFloat16,
                        )
                        for ek in range(4)
                        for i in range(4)
                    ]
                )

            # Off-diagonal blocks of C, in FP32 (BF16 round trips discard
            # residuals when the keys are strongly correlated), as three levels
            # of 16x16 products with every wave doing 4 of them:
            #   c21 = -C22 (L21 C11)    c32 = -C33 (L32 C22)    c43 = -C44 (L43 C33)
            #   c31 = -C33 (L31 C11 + L32 c21)   c42 = -C44 (L42 C22 + L43 c32)
            #   c41 = -C44 ((L41 C11 + L42 c21) + L43 c31)
            # Each block keeps the reference's MFMA sequence (bit-identical);
            # partial sums cross waves through LDS in the accumulator layout,
            # each written over a slot its own wave has finished reading.
            # Slots: 0-3 C11..C44, 4 L21, 5 L31, 6 L32, 7 L41, 8 L42, 9 L43,
            # 10 L42 C22 (then c42).
            def _ld_a(slot):
                return _load_fp32_tile_raw(s_A, 16 * slot, 0, wave_copy_A32, lds_copy32)

            def _ld_bt(slot):
                return _load_fp32_tile_raw(
                    s_A, 16 * slot, 0, wave_copy_B32, lds_copy32, True
                )

            def _ld_c(slot):
                return _load_fp32_tile_raw(s_A, 16 * slot, 0, wave_copy_C32, lds_copy32)

            def _st_c(slot, val):
                _store_fp32_tile(s_A, 16 * slot, 0, val, wave_copy_C32, lds_copy32)

            kept = z4
            if warp == 0:
                kept = -_mfma16_f32(_ld_a(1), _mfma16_f32(_ld_a(4), _ld_bt(0), z4), z4)
                _st_c(4, kept)  # c21
            if warp == 1:
                kept = -_mfma16_f32(_ld_a(2), _mfma16_f32(_ld_a(6), _ld_bt(1), z4), z4)
            if warp == 2:
                kept = -_mfma16_f32(_ld_a(3), _mfma16_f32(_ld_a(9), _ld_bt(2), z4), z4)
            if warp == 3:
                _st_c(5, _mfma16_f32(_ld_a(5), _ld_bt(0), z4))  # L31 C11
                _st_c(10, _mfma16_f32(_ld_a(8), _ld_bt(1), z4))  # L42 C22
            gpu.barrier()

            if warp == 0:
                t = _mfma16_f32(_ld_a(6), fx.Float32x4(kept), _ld_c(5))
                _st_c(5, -_mfma16_f32(_ld_a(2), fx.Float32x4(t), z4))  # c31
            if warp == 1:
                t = _mfma16_f32(_ld_a(9), fx.Float32x4(kept), _ld_c(10))
                _st_c(10, -_mfma16_f32(_ld_a(3), fx.Float32x4(t), z4))  # c42
            if warp == 2:
                t = _mfma16_f32(_ld_a(7), _ld_bt(0), z4)
                _st_c(7, _mfma16_f32(_ld_a(8), _ld_c(4), t))  # L41 C11 + L42 c21
            gpu.barrier()

            if warp == 3:
                t = _mfma16_f32(_ld_a(9), _ld_c(5), _ld_c(7))
                _st_c(7, -_mfma16_f32(_ld_a(3), fx.Float32x4(t), z4))  # c41
            # L32 and L42 are dead now: park c32 and c43 there.
            if warp == 1:
                _st_c(6, kept)  # c32
            if warp == 2:
                _st_c(8, kept)  # c43
            gpu.barrier()

            # Every block of C to bf16 once, in place: each wave converts its
            # share and rewrites the slot as 64 lanes x 8 bytes of A operand.
            def _c_to_bf16(slots):
                vals = _cvt_bf16_exact(
                    [
                        _load_fp32_tile_raw(s_A, 16 * sl, 0, wave_copy_A32, lds_copy32)
                        for sl in slots
                    ]
                )
                for sl, v in zip(slots, vals):
                    _store_vec(
                        lds_copy64,
                        fx.slice(s_Cb4, (sl * SLOT_CELLS + lane, None)),
                        v,
                        4,
                        fx.BFloat16,
                    )

            if warp == 0:
                _c_to_bf16([0, 1, 4])
            if warp == 1:
                _c_to_bf16([2, 5, 6])
            if warp == 2:
                _c_to_bf16([3, 7])
            if warp == 3:
                _c_to_bf16([10, 8])
            gpu.barrier()

            # ---- WY, split by output feature block: waves 0/1 compute u_bar
            # features [64 * (warp & 1), +64), waves 2/3 the same block of w_bar,
            # for all 64 tokens with every MFMA operand in registers. Column n of
            # tile en is feature 4n + en of the block, so a lane's four tiles span
            # 4 consecutive features: its right-hand side is rows 16ek + 4q + i
            # x 8 bytes and its outputs are rows 16s + 4q + p x 8 bytes, each a
            # full 128-byte row per 16 lanes. The C tiles above the diagonal stay
            # in the product as zeros, which keeps 0 * inf = NaN of the reference.
            rhs_raw = _split(rhs, 4)

            def _store_rows(out, row0, bf):
                for p in range_constexpr(4):
                    _store_vec(
                        buf_copy64,
                        fx.slice(out, (row0 + 4 * lane_q + p, f4, None)),
                        bf[p],
                        4,
                        fx.BFloat16,
                    )

            # u_bar scales by beta (s_gb[BT:]), w_bar by beta * exp(g) (s_gb[:BT]).
            sc_q0 = is_u.select(BT // 4, 0) + lane_q
            xb = []
            for ek in range_constexpr(4):
                sc = _load_vec(
                    lds_copy128_f32,
                    fx.slice(s_gb4, (sc_q0 + 4 * ek, None)),
                    4,
                    fx.Float32,
                )
                xf = [rhs_raw[4 * ek + i].to(fx.Float32) * sc[i] for i in range(4)]
                xb += _cvt_bf16_exact(
                    [
                        fx.Vector.from_elements(
                            [xf[i][en] for i in range(4)], dtype=fx.Float32
                        )
                        for en in range(4)
                    ],
                    probe=xf,
                )
            zero_bf4 = fx.Vector.filled((4,), 0.0, fx.BFloat16)
            for s in range_constexpr(4):
                c_row = [
                    _load_vec(
                        lds_copy64,
                        fx.slice(s_Cb4, (C_SLOT[(s, ek)] * SLOT_CELLS + lane, None)),
                        4,
                        fx.BFloat16,
                    )
                    for ek in range(s + 1)
                ] + [zero_bf4] * (3 - s)
                acc = [fx.Vector.filled((4,), 0.0, fx.Float32) for _ in range(4)]
                for ek in range_constexpr(4):
                    for en in range_constexpr(4):
                        acc[en] = _mfma_bf16(c_row[ek], xb[4 * ek + en], acc[en])
                rows = [
                    fx.Vector.from_elements(
                        [acc[en][p] for en in range(4)], dtype=fx.Float32
                    )
                    for p in range(4)
                ]
                if is_u:
                    _emit_bf16(
                        rows, functools.partial(_store_rows, u_out, 16 * s), probe=acc
                    )
                else:
                    _emit_bf16(
                        rows, functools.partial(_store_rows, w_out, 16 * s), probe=acc
                    )

    @flyc.jit
    def launch_gdn_prepare(
        k_t: fx.Tensor,
        v_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        cu_t: fx.Tensor,
        wbar_t: fx.Tensor,
        ubar_t: fx.Tensor,
        gcs_t: fx.Tensor,
        T: fx.Int32,
        H: fx.Int32,
        Hg: fx.Int32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        rep = H // Hg
        gdn_prepare_kernel(
            k_t,
            v_t,
            g_t,
            beta_t,
            cu_t,
            wbar_t,
            ubar_t,
            gcs_t,
            T,
            H,
            Hg,
            (65536 + rep - 1) // rep,
        ).launch(
            grid=(grid_x, H, grid_y // H),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_gdn_prepare
