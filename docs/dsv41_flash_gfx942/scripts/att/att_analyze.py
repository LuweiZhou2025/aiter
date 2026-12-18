"""Summarize a rocprofv3 --att trace of the gfx942 pf1 blockscale GEMM (one traced CU).

Per WG (8 waves): prologue = WG start -> first MFMA, main loop = first -> last MFMA, epilogue = last MFMA -> WG end.
Loop MFMA efficiency = MFMA cycles issued per SIMD / loop window (16 cycles per v_mfma_f32_16x16x32_fp8).
Instruction records are [time, type, stall, duration, code index]; times are shader-clock cycles.

usage: python att_analyze.py <ui_output_agent_*_dispatch_* dir> [K]
"""

import glob
import json
import os
import re
import sys
from collections import defaultdict

MFMA_CYCLES = 16


def category(isa):
    op = isa.split()[0] if isa else ""
    if op.startswith("v_mfma"):
        return "mfma"
    for prefix, name in (("s_barrier", "barrier"), ("s_waitcnt", "waitcnt"), ("ds_", "lds"), ("buffer_load", "vmem load"),
                         ("buffer_store", "vmem store"), ("global_", "vmem"), ("s_buffer_load", "smem"), ("s_load", "smem"),
                         ("s_endpgm", "endpgm"), ("v_", "valu"), ("s_", "salu")):
        if op.startswith(prefix):
            return name
    return "other"


def main(path, K=None):
    code = json.load(open(os.path.join(path, "code.json")))["code"]
    isa = [row[0] for row in code]
    rt = json.load(open(os.path.join(path, "realtime.json")))
    (g0, r0), (g1, r1) = rt["SE0"][0], rt["SE0"][-1]
    ghz = (g1 - g0) / (r1 - r0) * 0.1  # realtime ticks at 100 MHz
    waves = []
    for f in glob.glob(os.path.join(path, "se*_sm*_sl*_wv*.json")):
        w = json.load(open(f))["wave"]
        ins = w["instructions"]
        mf = [x[0] for x in ins if isa[x[4]].startswith("v_mfma")]
        waves.append(dict(simd=w["simd"], begin=w["begin"], end=w["end"], ins=ins, mfma=mf))
    waves.sort(key=lambda w: w["begin"])
    wgs = [waves[i:i + 8] for i in range(0, len(waves), 8)]
    rows, phase_ins = [], defaultdict(lambda: defaultdict(float))
    for g in wgs:
        b = min(w["begin"] for w in g)
        e = max(w["end"] for w in g)
        f = min(w["mfma"][0] for w in g if w["mfma"])
        l = max(w["mfma"][-1] for w in g if w["mfma"]) + MFMA_CYCLES
        per_simd = defaultdict(int)
        for w in g:
            per_simd[w["simd"]] += len(w["mfma"])
        eff = sum(per_simd.values()) * MFMA_CYCLES / (len(per_simd) * (l - f))
        rows.append(dict(begin=b, end=e, pro=f - b, loop=l - f, epi=e - l, eff=eff, mfma=sum(per_simd.values()) // 8))
        for w in g:
            for x in w["ins"]:
                ph = "prologue" if x[0] < f else ("epilogue" if x[0] >= l else "loop")
                phase_ins[ph][category(isa[x[4]])] += x[3] / 8
    print(f"traced CU: {len(waves)} waves = {len(wgs)} WGs, shader clock {ghz:.3f} GHz (realtime.json)")
    print(f"{'WG':>3} {'start':>8} {'prologue':>9} {'loop':>8} {'epilogue':>9} {'gap>':>6} {'MFMA/wave':>9} {'loop eff':>8}  (cycles)")
    for i, r in enumerate(rows):
        gap = rows[i + 1]["begin"] - r["end"] if i + 1 < len(rows) else 0
        print(f"{i:3d} {r['begin'] - rows[0]['begin']:8d} {r['pro']:9d} {r['loop']:8d} {r['epi']:9d} {gap:6d} {r['mfma']:9d} {r['eff'] * 100:7.1f}%")
    n = len(rows)
    avg = {k: sum(r[k] for r in rows) / n for k in ("pro", "loop", "epi", "eff")}
    gaps = [rows[i + 1]["begin"] - rows[i]["end"] for i in range(n - 1)]
    span = rows[-1]["end"] - rows[0]["begin"]
    total_mfma = sum(len(w["mfma"]) for w in waves) * MFMA_CYCLES
    wg_cycles = avg["pro"] + avg["loop"] + avg["epi"]
    print(f"avg per WG: prologue {avg['pro']:.0f} ({avg['pro'] / ghz / 1e3:.2f} us, {avg['pro'] / wg_cycles * 100:.1f}%), "
          f"loop {avg['loop']:.0f} ({avg['loop'] / ghz / 1e3:.2f} us, {avg['loop'] / wg_cycles * 100:.1f}%), "
          f"epilogue {avg['epi']:.0f} ({avg['epi'] / ghz / 1e3:.2f} us, {avg['epi'] / wg_cycles * 100:.1f}%), "
          f"gap {sum(gaps) / max(len(gaps), 1):.0f}; loop MFMA eff {avg['eff'] * 100:.1f}%")
    print(f"CU span {span} cycles ({span / ghz / 1e3:.1f} us): MFMA busy {total_mfma / (4 * span) * 100:.1f}% of 4 SIMDs")
    if K:
        print(f"ideal loop cycles per WG (100% MFMA) = 4096 * K/128 = {4096 * K // 128}")
    for ph in ("prologue", "loop", "epilogue"):
        d = phase_ins[ph]
        tot = sum(d.values())
        top = sorted(d.items(), key=lambda kv: -kv[1])[:6]
        print(f"  {ph:8s} per-wave issue+stall cycles by type: " + ", ".join(f"{k} {v / n:.0f}" for k, v in top))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
