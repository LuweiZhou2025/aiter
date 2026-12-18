"""Markdown tables of report 02 from the raw JSON in ../data (medians over rounds/runs).

python make_tables.py > ../data/tables.md
"""

import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

DATA = os.path.join(HERE, "..", "data")
ORDER = list(C.SHAPES)


def med(v):
    return st.median(v)


def load_prefill():
    """(name, path) -> dict(us, MHz, W, n_runs) over all rounds of all prefill runs."""
    acc, rows, meta = {}, {}, {}
    for p in sorted(glob.glob(os.path.join(DATA, "prefill_m16384_run*.json"))):
        d = json.load(open(p))
        for r in d["rows"]:
            meta[r["name"]] = r
            for pth, runs in r["runs"].items():
                acc.setdefault((r["name"], pth), []).extend(runs)
    for key, runs in acc.items():
        rows[key] = {
            "us": med([x["us"] for x in runs]),
            "us_all": [round(x["us"], 1) for x in runs],
            "MHz": med([x["MHz"] for x in runs if x["MHz"] == x["MHz"]] or [float("nan")]),
            "W": med([x["W"] for x in runs if x["W"] == x["W"]] or [float("nan")]),
        }
    return rows, meta


def load_decode():
    """(name, M) -> row with per-variant us = median over runs of the per-run medians."""
    runs = {}
    for p in sorted(glob.glob(os.path.join(DATA, "decode_tp4_run*.json"))):
        for r in json.load(open(p))["rows"]:
            runs.setdefault((r["name"], r["M"]), []).append(r)
    out = {}
    for key, rs in runs.items():
        r = dict(rs[0])
        for lab in ("fly", "tri_gemm", "tri_full", "q32", "ref_read"):
            vals = [x[f"{lab}_us"] for x in rs]
            r[f"{lab}_us"] = med(vals)
            r[f"{lab}_runs"] = [round(v, 2) for v in vals]
        out[key] = r
    return out


def load_peak():
    p = os.path.join(DATA, "peak_fp8.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {lab: {"tflops": med([x["tflops"] for x in rs]), "MHz": med([x["MHz"] for x in rs]), "W": med([x["W"] for x in rs]), "us": med([x["us"] for x in rs])} for lab, rs in d["results"].items()}


def table(hdr, rows):
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def main():
    pre, meta = load_prefill()
    dec = load_decode()
    peak = load_peak()
    best = None
    if peak:
        print("## 可达 FP8 峰值（持续运行，750 W）\n")
        table(["测试", "时间 (µs)", "TFLOPS", "功耗 (W)", "GFX 时钟 (MHz)", "按时钟折算的峰值", "占折算峰值"],
              [[lab, f"{v['us']:.1f}", f"{v['tflops']:.0f}", f"{v['W']:.0f}", f"{v['MHz']:.0f}",
                f"{C.PEAK_FP8_TFLOPS * v['MHz'] / C.CLOCK_PEAK_MHZ:.0f}", f"{100 * v['tflops'] / (C.PEAK_FP8_TFLOPS * v['MHz'] / C.CLOCK_PEAK_MHZ):.0f}%"] for lab, v in peak.items()])
        best_lab = max((lab for lab in peak if lab != "mfma"), key=lambda lab: peak[lab]["tflops"])
        best = peak[best_lab]["tflops"]
        print(f"best large GEMM: {best_lab} {best:.0f} TFLOPS\n")

    if pre:
        m = 16384
        print("## 任务 2：prefill M=16384，FlyDSL A8W8（GEMM 本身）\n")
        rows = []
        for name in ORDER:
            if (name, "fly_gemm") not in pre:
                continue
            n, k = C.SHAPES[name][:2]
            r = pre[(name, "fly_gemm")]
            t = r["us"]
            flop = 2 * m * n * k
            tf = flop / t / 1e6
            b = C.bytes_a8w8_s1(m, n, k)
            ai = flop / b
            bw_roof = ai * C.BW_ACHIEVABLE
            clk_peak = C.PEAK_FP8_TFLOPS * r["MHz"] / C.CLOCK_PEAK_MHZ
            roofs = [min(C.PEAK_FP8_TFLOPS, bw_roof), min(clk_peak, bw_roof)] + ([min(best, bw_roof)] if best else [])
            s1 = pre[(name, "s1_full")]["us"]
            rows.append([C.LABELS[name], f"{n}×{k}", f"{t:.1f}", f"{tf:.0f}", f"{r['MHz']:.0f} / {r['W']:.0f}", f"{ai:.0f}",
                         f"{100 * tf / roofs[0]:.1f}%", f"{clk_peak:.0f}", f"{100 * tf / roofs[1]:.1f}%"]
                        + ([f"{100 * tf / roofs[2]:.1f}%"] if best else [])
                        + [f"{s1:.1f}", f"{flop / s1 / 1e6:.0f}"])
        table(["GEMM", "N×K", "时间 (µs)", "TFLOPS", "时钟 (MHz) / 功耗 (W)", "AI (FLOP/B)", "占理论峰值 2615",
               "按时钟折算峰值", "占折算峰值"] + (["占实测可达峰值"] if best else []) + ["量化+GEMM (µs)", "量化+GEMM TFLOPS"], rows)

    if dec:
        print("## 任务 2 补充：A16W8 M=32/64\n")
        rows = []
        for name in ORDER:
            for m in (32, 64):
                if (name, m) not in dec:
                    continue
                r = dec[(name, m)]
                n, k = r["N"], r["K"]
                t = r["fly_us"]
                flop = 2 * m * n * k
                b = C.bytes_a16w8(m, n, k)
                ai = flop / b
                roof = min(C.PEAK_BF16_TFLOPS, ai * C.BW_ACHIEVABLE)
                tf = flop / t / 1e6
                rows.append([C.LABELS[name], f"{n}×{k}", str(m), f"{t:.2f}", f"{tf:.1f}", f"{b / t / 1e6:.2f}", f"{ai:.0f}", f"{roof:.0f}", f"{100 * tf / roof:.0f}%", f"{100 * tf / C.PEAK_BF16_TFLOPS:.1f}%"])
        table(["GEMM", "N×K", "M", "时间 (µs)", "TFLOPS", "带宽 (TB/s)", "AI", "roof (TFLOPS)", "占 roof", "占 BF16 峰值"], rows)

        print("## 任务 3：decode A16W8（M = 4–64）\n")
        rows = []
        for name in ORDER:
            for m in (4, 8, 16, 32, 64):
                if (name, m) not in dec:
                    continue
                r = dec[(name, m)]
                n, k = r["N"], r["K"]
                t = r["fly_us"]
                flop = 2 * m * n * k
                b = C.bytes_a16w8(m, n, k)
                ai = flop / b
                tf = flop / t / 1e6
                bw = b / t / 1e6
                roof = min(C.PEAK_BF16_TFLOPS, ai * C.BW_ACHIEVABLE)
                tmin = b / C.BW_ACHIEVABLE / 1e6
                ref = r["ref_read_us"]
                rows.append([C.LABELS[name], f"{n}×{k}", str(m), f"{t:.2f}", f"{b / 1e6:.2f}", f"{ai:.1f}", f"{tf:.1f}", f"{bw:.2f}",
                             f"{100 * bw / C.BW_THEORY:.0f}%", f"{roof:.1f}", f"{100 * tf / roof:.0f}%", f"{t - tmin:.2f}", f"{ref:.2f}", f"{100 * ref / t:.0f}%"])
        table(["GEMM", "N×K", "M", "kernel 时间 (µs)", "读写量 (MB)", "AI (FLOP/B)", "实测 TFLOPS", "实测带宽 (TB/s)", "占理论带宽",
               "可行 roof (TFLOPS)", "达到可行 roof", "距可行 roof (µs)", "同尺寸纯读 (µs)", "相对纯读"], rows)

    if pre:
        m = 16384
        print("## 任务 4：prefill M=16384，Triton MXFP8（调优后） vs FlyDSL\n")
        rows = []
        tot = {"tri_gemm": 0, "fly_gemm": 0, "tri_full": 0, "s1_full": 0}
        tot_full = dict(tot)
        for name in ORDER:
            if (name, "fly_gemm") not in pre:
                continue
            n, k, calls, _ = C.SHAPES[name]
            tg, fg = pre[(name, "tri_gemm")]["us"], pre[(name, "fly_gemm")]["us"]
            tq, sq = pre[(name, "tri_full")]["us"], pre[(name, "s1_full")]["us"]
            for lab, v in (("tri_gemm", tg), ("fly_gemm", fg), ("tri_full", tq), ("s1_full", sq)):
                tot[lab] += calls * v
                tot_full[lab] += C.FULL_PREFILL_CALLS[name] * v
            flop = 2 * m * n * k
            b = C.bytes_a8w8_s1(m, n, k)
            rows.append([C.LABELS[name], f"{n}×{k}", str(calls), f"{tg:.0f}", f"{fg:.0f}", f"{tg - fg:.0f}", f"{tg / fg:.2f}×",
                         f"{tq:.0f}", f"{sq:.0f}", f"{tq - sq:.0f}", f"{tq / sq:.2f}×", f"{flop / fg / 1e6:.0f}", f"{b / fg / 1e6:.2f}",
                         f"{pre[(name, 'q32')]['us']:.0f} / {pre[(name, 'q128')]['us']:.0f}"])
        table(["GEMM", "N×K", "次/step", "Triton GEMM (µs)", "FlyDSL GEMM (µs)", "省 (µs)", "加速", "Triton 量化+GEMM (µs)",
               "S1 量化+GEMM (µs)", "省 (µs)", "加速", "FlyDSL TFLOPS", "FlyDSL TB/s", "量化 1×32 / 1×128 (µs)"], rows)
        for lab, t in (("bounded replay（默认）", tot), ("全量 prefill", tot_full)):
            print(f"per-step {lab}: GEMM Triton {t['tri_gemm'] / 1e3:.1f} ms, FlyDSL {t['fly_gemm'] / 1e3:.1f} ms, saved {(t['tri_gemm'] - t['fly_gemm']) / 1e3:.1f} ms ({t['tri_gemm'] / t['fly_gemm']:.2f}x); "
                  f"quant+GEMM Triton {t['tri_full'] / 1e3:.1f} ms, S1 {t['s1_full'] / 1e3:.1f} ms, saved {(t['tri_full'] - t['s1_full']) / 1e3:.1f} ms ({t['tri_full'] / t['s1_full']:.2f}x)")
        print()

    if dec:
        print("## 任务 4：decode，Triton MXFP8（调优后） vs FlyDSL A16W8\n")
        rows = []
        tot = {}
        for name in ORDER:
            for m in (4, 8, 16, 32, 64):
                if (name, m) not in dec:
                    continue
                r = dec[(name, m)]
                n, k, calls = r["N"], r["K"], r["calls_decode_step"]
                f, tg, tq = r["fly_us"], r["tri_gemm_us"], r["tri_full_us"]
                t = tot.setdefault(m, {"fly": 0, "tri_gemm": 0, "tri_full": 0})
                t["fly"] += calls * f
                t["tri_gemm"] += calls * tg
                t["tri_full"] += calls * tq
                flop = 2 * m * n * k
                b = C.bytes_a16w8(m, n, k)
                rows.append([C.LABELS[name], f"{n}×{k}", str(m), str(calls), f"{tg:.2f}", f"{tq:.2f}", f"{f:.2f}", f"{tg - f:.2f}", f"{tg / f:.2f}×",
                             f"{tq - f:.2f}", f"{tq / f:.2f}×", f"{flop / f / 1e6:.1f}", f"{b / f / 1e6:.2f}"])
        table(["GEMM", "N×K", "M", "次/step", "Triton GEMM (µs)", "Triton 量化+GEMM (µs)", "FlyDSL A16W8 (µs)", "省 vs GEMM (µs)", "加速 vs GEMM",
               "省 vs 量化+GEMM (µs)", "加速 vs 量化+GEMM", "FlyDSL TFLOPS", "FlyDSL TB/s"], rows)
        rows = []
        for m, t in sorted(tot.items()):
            rows.append([str(m), f"{t['tri_gemm']:.0f}", f"{t['tri_full']:.0f}", f"{t['fly']:.0f}", f"{t['tri_gemm'] - t['fly']:.0f}", f"{t['tri_gemm'] / t['fly']:.2f}×",
                         f"{t['tri_full'] - t['fly']:.0f}", f"{t['tri_full'] / t['fly']:.2f}×"])
        table(["M", "Triton GEMM (µs/step)", "Triton 量化+GEMM (µs/step)", "FlyDSL A16W8 (µs/step)", "省 vs GEMM", "加速", "省 vs 量化+GEMM", "加速"], rows)

        print("## 精度（相对 FP32 参考的 rel L2）\n")
        rows = []
        for name in ORDER:
            rs = [dec[(name, m)] for m in (4, 64) if (name, m) in dec]
            if not rs:
                continue
            a = meta.get(name, {}).get("accuracy", {})
            rows.append([C.LABELS[name], " / ".join(f"{r['fly_rel_l2']:.1e}" for r in rs), " / ".join(f"{r['tri_rel_l2']:.1e}" for r in rs),
                         f"{a.get('fly_rel_l2', float('nan')):.1e}", f"{a.get('tri_rel_l2', float('nan')):.1e}"])
        table(["GEMM", "A16W8 M=4/64", "Triton M=4/64", "S1 A8W8 M=16384", "Triton M=16384"], rows)


def write_csv(pre, dec):
    """Aggregated medians: ../data/prefill_m16384_summary.csv, ../data/decode_tp4_summary.csv."""
    import csv

    with open(os.path.join(DATA, "prefill_m16384_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        paths = ["fly_gemm", "q128", "s1_full", "tri_gemm", "q32", "tri_full"]
        w.writerow(["name", "N", "K", "M", "calls_prefill_step"] + [f"{p}_us" for p in paths] + ["fly_gemm_MHz", "fly_gemm_W"])
        for name in ORDER:
            if (name, "fly_gemm") in pre:
                n, k, calls, _ = C.SHAPES[name]
                w.writerow([name, n, k, 16384, calls] + [f"{pre[(name, p)]['us']:.2f}" for p in paths]
                           + [f"{pre[(name, 'fly_gemm')]['MHz']:.0f}", f"{pre[(name, 'fly_gemm')]['W']:.0f}"])
    with open(os.path.join(DATA, "decode_tp4_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        labs = ["fly", "tri_gemm", "tri_full", "q32", "ref_read"]
        w.writerow(["name", "N", "K", "M", "calls_decode_step", "fly_cfg"] + [f"{lab}_us" for lab in labs] + ["fly_rel_l2", "tri_rel_l2"])
        for name in ORDER:
            for m in (4, 8, 16, 32, 64):
                if (name, m) in dec:
                    r = dec[(name, m)]
                    w.writerow([name, r["N"], r["K"], m, r["calls_decode_step"], r["fly_cfg"]] + [f"{r[f'{lab}_us']:.3f}" for lab in labs]
                               + [f"{r['fly_rel_l2']:.2e}", f"{r['tri_rel_l2']:.2e}"])


if __name__ == "__main__":
    main()
    write_csv(load_prefill()[0], load_decode())
