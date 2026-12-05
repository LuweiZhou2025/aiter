# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GDN prefill front end for gfx942: in_proj qkvz -> varlen causal conv(4) + SiLU ->
q/k/v split -> q/k L2 norm, in one pass (replaces cat + causal_conv1d_fwd + qkv split +
2x l2norm).

Grid (max_chunks, 2H + HV, seq): one workgroup per (128-token chunk, head, sequence).
Each thread owns 8 channels (one 16 B vector) of 8 consecutive tokens and keeps the
3-token causal halo in registers; the 16 lanes of a token sit in one DPP row, so the
per-token L2 norm is a DPP all-reduce. Numerics follow the Triton kernels: products are
rounded to bf16, accumulated in fp32, SiLU, rounded to bf16, then y / sqrt(sum y^2 + eps).
The chunk-0 workgroup of a sequence reads the initial conv state (when has_initial_state)
and writes the final conv state (raw inputs of the last 3 tokens), like the Triton kernel.

The kernel is VALU-issue bound (v_exp / v_rcp of the SiLU alone are a third of it), so
the arithmetic runs on channel pairs in gfx942's packed fp32 (v_pk_mul / v_pk_fma /
v_pk_add) and every step is bit-identical to the scalar formulation above:
  * bf16(x * w) is a Veltkamp split with the 2^16 + 1 factor folded into the weight
    (w * 65537 is exact) and the residual from one fma: 3 packed ops per 2 products;
  * per-sequence buffer descriptors bound the token rows: rows before / after the
    sequence read as 0 and stores past it are dropped (no clamps, no per-token branches);
  * fp32 -> bf16 RNE is integer bfe + add3 with one v_perm per output pair;
  * v heads skip the L2 norm; q/k heads use fused DPP adds and the exact sqrt without
    its denormal rescale (the argument is >= eps);
  * conv + SiLU of a token is shared code and only its epilogue branches on the
    (uniform) head kind, which keeps the allocation at 168 VGPRs (3 waves per SIMD).
w * 65537 overflows for |w| > 2^111: a wave holding such (or NaN) weights runs the
reference product rounding instead. Only NaN sign / payload bits can differ from the
scalar formulation (LLVM may commute operands of the NaN-producing ops).
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import vector as mlir_vector
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import GTensor, _to_raw

_LOG2E = math.log2(math.e)
_D = 128
_OCT = 8  # channels per thread
_LANES_PER_TOK = _D // _OCT  # 16 (one DPP row)
_NT = 256
_TG = 8  # tokens per thread
_CHUNK = (_NT // _LANES_PER_TOK) * _TG  # 128
_ROWS = _TG + 3  # token rows a thread reads (3-token causal halo)
_VELTKAMP = 65537.0  # 2^16 + 1: splits an fp32 into its bf16-rounded high part
_HI16 = -65536  # 0xFFFF0000
_PACK_HI16_SEL = 0x07060302  # v_perm_b32: high halves of (src_lo, src_hi) -> one word
_DPP_ROW16 = (177, 78, 0x141, 0x140)  # xor1, xor2, half_mirror, mirror


def _dpp_add(x, ctrl):
    """x + x[lane'] in a 16-lane row as one v_add_f32_dpp (undef old + bound_ctrl let
    LLVM fold the DPP move)."""
    i = fx.Float32(x).bitcast(fx.Int32)
    r = llvm.call_intrinsic(
        fx.Int32.ir_type,
        "llvm.amdgcn.update.dpp.i32",
        [
            llvm.UndefOp(fx.Int32.ir_type).result,
            fx.Int32(i).ir_value(),
            fx.Int32(ctrl).ir_value(),
            fx.Int32(0xF).ir_value(),
            fx.Int32(0xF).ir_value(),
            fx.Boolean(True).ir_value(),
        ],
        [],
        [],
    )
    return fx.Float32(x) + fx.Int32(r).bitcast(fx.Float32)


def _sload_i32(mem, elem_idx):
    addr = GTensor.get_llvm_ptr(None, mem, fx.Int64(elem_idx) * fx.Int64(4))
    p = llvm.IntToPtrOp(llvm.PointerType.get(address_space=4), addr).result
    return fx.Int32(llvm.LoadOp(T.i32, p, alignment=4, invariant=True).result)


def _elems(vec, n):
    return [fx.Float32(mlir_vector.ExtractOp(_to_raw(vec), [], [i]).result) for i in range(n)]


def _rsrc_at(addr, nbytes):
    """Buffer descriptor at i64 address ``addr`` covering ``nbytes``: the hardware returns
    0 for loads and drops stores outside it."""
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=_to_raw(fx.Int64(nbytes)))


def _ld16(rsrc, byte_off):
    """16 B buffer load as 4 dwords."""
    return fx.Vector(
        rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), rsrc, _to_raw(fx.Int32(byte_off)), _to_raw(fx.Int32(0)))
    )


def _st16(words, rsrc, byte_off):
    vec = fx.Vector.from_elements(words, dtype=fx.Int32)
    buffer_ops.buffer_store(_to_raw(vec), rsrc, _to_raw(fx.Int32(byte_off)), offset_is_bytes=True)


def _bf16_half(d, h):
    """fp32 bits of bf16 element ``h`` (0 = low half) of dword ``d``."""
    d = fx.Int32(d)
    return d << fx.Int32(16) if h == 0 else d & fx.Int32(_HI16)


def _pair(lo_bits, hi_bits):
    return fx.Vector.from_elements([lo_bits, hi_bits], dtype=fx.Int32).bitcast(fx.Float32)


def _unpack_row(row):
    """16 B of bf16 -> 4 fp32 channel pairs (2p, 2p+1), exact."""
    return [_pair(_bf16_half(row[p], 0), _bf16_half(row[p], 1)) for p in range(4)]


def _rne_bits(f):
    """fp32 -> bf16 RNE carried in the high half (low half is garbage): bfe + add3."""
    b = fx.Float32(f).bitcast(fx.Int32)
    return b + fx.Int32(0x7FFF) + ((b >> fx.Int32(16)) & fx.Int32(1))


def _pack_rne(v):
    """RNE of an fp32 pair packed into one bf16x2 word."""
    return fx.Int32(rocdl.perm_b32(_rne_bits(v[1]), _rne_bits(v[0]), _PACK_HI16_SEL))


def _exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, _to_raw(fx.Float32(x))))


def _rcp(x):
    return fx.Float32(rocdl.rcp(T.f32, _to_raw(fx.Float32(x))))


def _map2(fn, v):
    return fx.Vector.from_elements([fn(v[0]), fn(v[1])], dtype=fx.Float32)


def _silu(acc):
    return acc * _map2(_rcp, _map2(_exp2, acc * (-_LOG2E)) + 1.0)


def _sqrt_ieee(x):
    """llvm.sqrt.f32's correctly rounded expansion (v_sqrt_f32 + one-ulp fix-up) without
    the denormal rescale and the zero / inf passthrough: identical for x >= 2^-96, +inf
    and NaN, which covers ss + eps."""
    s = fx.Float32(rocdl.sqrt(T.f32, _to_raw(fx.Float32(x))))
    sb = s.bitcast(fx.Int32)
    s_dn = (sb + fx.Int32(-1)).bitcast(fx.Float32)
    s_up = (sb + fx.Int32(1)).bitcast(fx.Float32)
    r_dn = fx.Float32(fx.fma(-s_dn, s, x))
    r_up = fx.Float32(fx.fma(-s_up, s, x))
    s = (r_dn <= fx.Float32(0.0)).select(s_dn, s)
    return (r_up > fx.Float32(0.0)).select(s_up, s)


def _vselect(cond, a, b):
    return fx.Vector(mlir_arith.SelectOp(_to_raw(cond), _to_raw(a), _to_raw(b)).result)


def _tree_sum(vals):
    while len(vals) > 1:
        vals = [vals[i] + vals[i + 1] for i in range(0, len(vals), 2)]
    return vals[0]


def _conv_fast(xr, W, Wv):
    """Causal conv of one token for the 4 channel pairs; xr = its 4 input rows (oldest
    first). bf16(x*w) = c + fma(x, w, -c) at tap 0 (never -0, so the sum needs no +0.0
    start) and c - fma(-x, w, c) after, with c = x * (w * 65537) == (x*w) * 65537."""
    accs = []
    for p in range(4):
        xv = xr[0][p]
        c = xv * Wv[p][0]
        acc = c + fx.Vector(fx.fma(xv, W[p][0], -c))
        for j in range(1, 4):
            xv = xr[j][p]
            c = xv * Wv[p][j]
            acc = acc + (c - fx.Vector(fx.fma(-xv, W[p][j], c)))
        accs.append(acc)
    return accs


def _qk_words(ys, eps):
    """bf16 y, y / sqrt(sum_row y^2 + eps), packed."""
    ym = [_pair(_rne_bits(y[0]) & fx.Int32(_HI16), _rne_bits(y[1]) & fx.Int32(_HI16)) for y in ys]
    sq = [v * v for v in ym]
    ss = sq[0][0] + sq[0][1]
    for c in range(2, _OCT):
        ss = ss + sq[c // 2][c % 2]
    for ctrl in _DPP_ROW16:
        ss = _dpp_add(ss, ctrl)
    inv = _rcp(_sqrt_ieee(ss + fx.Float32(eps)))
    invv = fx.Vector.from_elements([inv, inv], dtype=fx.Float32)
    return [_pack_rne(v * invv) for v in ym]


def _conv_ref(xr, W, Wv):
    """The reference product rounding c' - (c' - x*w), c' = (x*w) * 65537 (any weight)."""
    accs = []
    zero2 = fx.Vector.from_elements([fx.Float32(0.0), fx.Float32(0.0)], dtype=fx.Float32)
    for p in range(4):
        acc = zero2
        for j in range(4):
            prod = xr[j][p] * W[p][j]
            c = prod * _VELTKAMP
            acc = acc + (c - (c - prod))
        accs.append(acc)
    return accs


def _emit_tokens(conv, rows, W, Wv, is_qk, eps, o_seq, ooff, o_rowb):
    """conv + SiLU of the 8 tokens as shared code; only each token's epilogue branches on
    the (uniform) head kind, so no row unpack is hoisted above a branch."""
    xs = [_unpack_row(rows[r]) for r in range(3)]
    for t in range(_TG):
        xs.append(_unpack_row(rows[t + 3]))
        ys = [_silu(a) for a in conv(xs[t:t + 4], W, Wv)]
        tail_if = scf.IfOp(_to_raw(is_qk), results_=[T.i32] * 4, has_else=True)
        with ir.InsertionPoint(tail_if.then_block):
            scf.YieldOp([_to_raw(w) for w in _qk_words(ys, eps)])
        with ir.InsertionPoint(tail_if.else_block):
            scf.YieldOp([_to_raw(_pack_rne(y)) for y in ys])
        _st16([fx.Int32(w) for w in tail_if.results], o_seq, ooff + fx.Int32(t) * o_rowb)


@functools.lru_cache(maxsize=None)
def create_gdn_prefill_front_kernel(num_k_heads: int, num_v_heads: int, l2_eps: float = 1e-6):
    H, HV, D = num_k_heads, num_v_heads, _D
    QK_DIM = 2 * H * D
    NG = 2 * H + HV
    QK_ROW = H * D * 2  # bytes per token of q / k
    V_ROW = HV * D * 2
    name = f"gdn_prefill_front_h{H}x{HV}_d{D}"

    @flyc.kernel(name=name, known_block_size=[_NT, 1, 1])
    def kernel(
        x_mem: fx.Tensor,  # qkvz [T, >= QK_DIM + HV*D] bf16
        conv_w_mem: fx.Tensor,  # [conv_dim, 4] bf16 contiguous
        conv_state_mem: fx.Tensor,  # [slots, conv_dim, 3] bf16 (inner contiguous)
        cache_idx_mem: fx.Tensor,  # int32 [N]
        has_init_mem: fx.Tensor,  # int32 [N]
        cu_mem: fx.Tensor,  # int32 [N + 1]
        q_mem: fx.Tensor,  # bf16 [T, H, D]
        k_mem: fx.Tensor,  # bf16 [T, H, D]
        v_mem: fx.Tensor,  # bf16 [T, HV, D]
        stride_x_tok: fx.Int32,
        stride_conv_slot: fx.Int64,
        max_chunks: fx.Int32,
    ):
        vec8_bf16 = T.vec(_OCT, T.bf16)
        vec8_f32 = T.vec(_OCT, T.f32)
        x = GTensor(x_mem, dtype=T.bf16, shape=(-1,))
        conv_w = GTensor(conv_w_mem, dtype=T.bf16, shape=(-1,))

        tid = fx.thread_idx.x
        chunk = fx.block_idx.x
        grp = fx.block_idx.y
        seq = fx.block_idx.z
        start = _sload_i32(cu_mem, seq)
        seqlen = _sload_i32(cu_mem, seq + fx.Int32(1)) - start
        slot = _sload_i32(cache_idx_mem, seq)
        has_init = _sload_i32(has_init_mem, seq) != fx.Int32(0)

        oct_ = tid % fx.Int32(_LANES_PER_TOK)
        tgi = tid // fx.Int32(_LANES_PER_TOK)
        tok0 = chunk * fx.Int32(_CHUNK) + tgi * fx.Int32(_TG)  # sequence-local

        is_q = grp < fx.Int32(H)
        is_qk = grp < fx.Int32(2 * H)
        ch0 = is_qk.select(grp * fx.Int32(D), fx.Int32(QK_DIM) + (grp - fx.Int32(2 * H)) * fx.Int32(D))
        ch = ch0 + oct_ * fx.Int32(_OCT)
        qk_head_off = (grp % fx.Int32(H)) * fx.Int32(D * 2) + oct_ * fx.Int32(16)
        v_head_off = (grp - fx.Int32(2 * H)) * fx.Int32(D * 2) + oct_ * fx.Int32(16)

        active = (chunk * fx.Int32(_CHUNK) < seqlen) & (slot >= fx.Int32(0))
        act_if = scf.IfOp(_to_raw(active), results_=[], has_else=False)
        with ir.InsertionPoint(act_if.then_block):
            # token rows tok0-3 .. tok0+7 of this sequence only: before its start or past
            # its end they read as +0.0 and only feed tokens that are never stored
            stride2 = stride_x_tok * fx.Int32(2)
            x_seq = _rsrc_at(
                GTensor.get_llvm_ptr(None, x_mem, fx.Int64(start) * fx.Int64(stride2)),
                fx.Int64(seqlen) * fx.Int64(stride2),
            )
            xoff = tok0 * stride2 + ch * fx.Int32(2)
            rows = [_ld16(x_seq, xoff + fx.Int32(r - 3) * stride2) for r in range_constexpr(_ROWS)]
            # conv taps of my 8 channels: w[c*4 + j]
            wl = [_ld16(conv_w.rsrc, ch * fx.Int32(8) + fx.Int32(16 * i)) for i in range_constexpr(4)]

            # the halo rows before the sequence start come from the initial conv state
            # s[c*3 + k] (only the chunk-0 / token-group-0 lanes read them)
            cs = GTensor(
                conv_state_mem,
                dtype=T.bf16,
                shape=(-1,),
                static_bytes_offset_i64=fx.Int64(slot) * stride_conv_slot * fx.Int64(2),
            )
            vec4_i32 = T.vec(4, T.i32)
            init_if = scf.IfOp(
                _to_raw((chunk == fx.Int32(0)) & has_init), results_=[vec4_i32] * 3, has_else=True
            )
            with ir.InsertionPoint(init_if.then_block):
                sw = []
                for i in range_constexpr(3):
                    sv = fx.Vector(cs.vec_load((ch * fx.Int32(3) + fx.Int32(i * 8),), 8)).bitcast(fx.Int32)
                    sw += [sv[q] for q in range(4)]
                first = tgi == fx.Int32(0)
                patched = []
                for k3 in range_constexpr(3):
                    words = []
                    for q in range_constexpr(4):
                        e_lo, e_hi = (2 * q) * 3 + k3, (2 * q + 1) * 3 + k3
                        h_lo, h_hi = e_lo % 2, e_hi % 2
                        sel = (2 * h_lo) | ((2 * h_lo + 1) << 8) | ((4 + 2 * h_hi) << 16) | ((5 + 2 * h_hi) << 24)
                        words.append(fx.Int32(rocdl.perm_b32(sw[e_hi // 2], sw[e_lo // 2], fx.Int32(sel))))
                    nv = fx.Vector.from_elements(words, dtype=fx.Int32)
                    patched.append(_to_raw(_vselect(first, nv, rows[k3])))
                scf.YieldOp(patched)
            with ir.InsertionPoint(init_if.else_block):
                scf.YieldOp([_to_raw(rows[k3]) for k3 in range(3)])
            rows = [fx.Vector(init_if.results[k3]) for k3 in range(3)] + rows[3:]

            # final conv state (raw inputs of the last 3 tokens): chunk-0 / token-group-0
            # threads, right after the halo read above (same lanes, program order), so the
            # in-place update needs no barrier; doing it here also keeps tgi out of the
            # register-tight token loop
            st_if = scf.IfOp(
                _to_raw((chunk == fx.Int32(0)) & (tgi == fx.Int32(0))), results_=[], has_else=False
            )
            with ir.InsertionPoint(st_if.then_block):
                sv = []
                for i in range_constexpr(3):
                    sv += _elems(cs.vec_load((ch * fx.Int32(3) + fx.Int32(i * 8),), 8).extf(vec8_f32), 8)
                tail = []
                for k3 in range_constexpr(3):
                    ri = seqlen - fx.Int32(3 - k3)
                    rc = (ri < fx.Int32(0)).select(fx.Int32(0), ri)
                    vals = x.vec_load(((start + rc) * stride_x_tok + ch,), 8).extf(vec8_f32)
                    tail.append((ri, _elems(vals, 8)))
                news = []
                for c in range_constexpr(_OCT):
                    for k3 in range_constexpr(3):
                        ri, vals = tail[k3]
                        # ri < 0 -> keep the shifted initial state: state index 3 + ri
                        s0, s1, s2 = sv[c * 3 + 0], sv[c * 3 + 1], sv[c * 3 + 2]
                        init_v = (ri == fx.Int32(-3)).select(
                            s0, (ri == fx.Int32(-2)).select(s1, s2)
                        )
                        init_v = has_init.select(init_v, fx.Float32(0.0))
                        news.append((ri < fx.Int32(0)).select(init_v, vals[c]).to(fx.BFloat16))
                for i in range_constexpr(3):
                    nv = mlir_vector.FromElementsOp(
                        vec8_bf16, [_to_raw(o) for o in news[i * 8:(i + 1) * 8]]
                    ).result
                    buffer_ops.buffer_store(nv, cs.rsrc, ch * fx.Int32(3) + fx.Int32(i * 8))
                scf.YieldOp([])

            # weight pairs W[p][j] = (w[2p][j], w[2p+1][j]) and the exact W * 65537
            W, Wv = [], []
            for p in range_constexpr(4):
                wp, wvp = [], []
                for j in range_constexpr(4):
                    w = _pair(_bf16_half(wl[p][j // 2], j % 2), _bf16_half(wl[p][2 + j // 2], j % 2))
                    wp.append(w)
                    wvp.append(w * _VELTKAMP)
                W.append(wp)
                Wv.append(wvp)
            # inf / NaN in any w * 65537 (fma tree: 10 packed ops for 16 pairs; a finite
            # product overflow only sends the wave down the reference path)
            pv = [Wv[p][j] for p in range(4) for j in range(4)]
            pv = [fx.Vector(fx.fma(pv[3 * i], pv[3 * i + 1], pv[3 * i + 2])) for i in range(5)] + [pv[15]]
            probe = _tree_sum(pv[:4]) + (pv[4] + pv[5])
            w_bad = ~fx.math.isfinite(probe[0] + probe[1])
            wave_ok = fx.Int64(rocdl.ballot(T.i64, _to_raw(w_bad))) == fx.Int64(0)

            # one output view (q, k or v rows of this sequence) for both paths
            qk_b = fx.Int64(start) * fx.Int64(QK_ROW)
            qk_addr = mlir_arith.SelectOp(
                _to_raw(is_q),
                GTensor.get_llvm_ptr(None, q_mem, qk_b),
                GTensor.get_llvm_ptr(None, k_mem, qk_b),
            ).result
            o_addr = mlir_arith.SelectOp(
                _to_raw(is_qk),
                qk_addr,
                GTensor.get_llvm_ptr(None, v_mem, fx.Int64(start) * fx.Int64(V_ROW)),
            ).result
            o_rowb = is_qk.select(fx.Int32(QK_ROW), fx.Int32(V_ROW))
            o_seq = _rsrc_at(o_addr, fx.Int64(seqlen) * fx.Int64(o_rowb))
            ooff = tok0 * o_rowb + is_qk.select(qk_head_off, v_head_off)

            fast_if = scf.IfOp(_to_raw(wave_ok), results_=[], has_else=True)
            with ir.InsertionPoint(fast_if.then_block):
                _emit_tokens(_conv_fast, rows, W, Wv, is_qk, l2_eps, o_seq, ooff, o_rowb)
                scf.YieldOp([])
            with ir.InsertionPoint(fast_if.else_block):
                # some lane of this wave has |w| > 2^111 (w * 65537 overflows) or NaN
                _emit_tokens(_conv_ref, rows, W, Wv, is_qk, l2_eps, o_seq, ooff, o_rowb)
                scf.YieldOp([])
            scf.YieldOp([])

    @flyc.jit
    def launch(
        x_mem: fx.Tensor,
        conv_w_mem: fx.Tensor,
        conv_state_mem: fx.Tensor,
        cache_idx_mem: fx.Tensor,
        has_init_mem: fx.Tensor,
        cu_mem: fx.Tensor,
        q_mem: fx.Tensor,
        k_mem: fx.Tensor,
        v_mem: fx.Tensor,
        stride_x_tok: fx.Int32,
        stride_conv_slot: fx.Int64,
        max_chunks: fx.Int32,
        num_seqs: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            x_mem, conv_w_mem, conv_state_mem, cache_idx_mem, has_init_mem, cu_mem,
            q_mem, k_mem, v_mem, stride_x_tok, stride_conv_slot, max_chunks,
        ).launch(grid=(max_chunks, NG, num_seqs), block=(_NT, 1, 1), stream=stream)

    launch.compile_hints = {
        # 168 VGPRs: 3 waves per SIMD (the unconstrained allocation lands just above)
        "waves_per_eu": 3,
        "llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16},
    }
    return launch


CHUNK_TOKENS = _CHUNK
__all__ = ["create_gdn_prefill_front_kernel", "CHUNK_TOKENS"]
