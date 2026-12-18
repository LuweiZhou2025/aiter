"""Shared setup of the report-02 benchmarks: DeepSeek-V4.1-Flash TP4 per-rank dense
FP8 linears, the four weight formats built from one UE8M0 32x32 E4M3FN checkpoint
tensor, byte/FLOP models and timing helpers (one gfx942 GPU).

Weight formats (all from the same checkpoint bytes):
  ckpt      E4M3FN [N, K] + power-of-two FP32 32x32 scales (what the model ships)
  s1        sglang convert_ue8m0_block32_to_block128_fnuz -> FNUZ [N, KP] + FP32
            128x128 scales, shuffle_weight(.., (16, 16)) (FlyDSL A8W8 pf1 / A16W8)
  tri_b     sglang Triton 32x32 operand: FN bytes read as FNUZ (-0 -> 0), scale x2
  tri_a     aiter Triton gemm_afp8wfp8 operand: FN bytes + E8M0 (uint8) 32x32 codes
"""

import os
import re
import subprocess
import threading
import time

import torch

# name -> (N, K, prefill calls per 16K step, decode calls per step)
# prefill: decoder SWA bounded replay (default on ROCm) runs layers 0-19 on all
# rows and layers 20-39 on the last 128 rows of each request only.
SHAPES = {
    "wqkv_a": (1792, 5120, 20, 40),
    "wq_b": (8192, 1280, 20, 40),
    "wo_b": (5120, 2048, 20, 40),
    "shared_w13": (1152, 5120, 20, 40),
    "shared_w2": (5120, 576, 20, 40),
    "indexer_wq_b": (4096, 1280, 3, 8),
    "engram_wkv": (25600, 6144, 2, 2),
}
LABELS = {
    "wqkv_a": "wqkv_a（复制）",
    "wq_b": "wq_b",
    "wo_b": "wo_b",
    "shared_w13": "shared w13",
    "shared_w2": "shared w2",
    "indexer_wq_b": "indexer wq_b（复制）",
    "engram_wkv": "engram wkv（复制）",
}
# full-prefill (no bounded replay) calls per step, for reference
FULL_PREFILL_CALLS = {"wqkv_a": 40, "wq_b": 40, "wo_b": 40, "shared_w13": 40, "shared_w2": 40, "indexer_wq_b": 8, "engram_wkv": 2}

PEAK_FP8_TFLOPS = 2614.9  # 304 CU x 4 SIMD x 1024 FLOP/clk x 2.1 GHz
PEAK_BF16_TFLOPS = 1307.4
CLOCK_PEAK_MHZ = 2100.0
BW_THEORY = 5.325  # TB/s
BW_ACHIEVABLE = 4.2  # TB/s

FN = torch.float8_e4m3fn
FNUZ = torch.float8_e4m3fnuz


def kpad(k):
    return -(-k // 128) * 128


def checkpoint(n, k, seed=0):
    """E4M3FN [N, K] + FP32 power-of-two scales [N/32, K/32], as V4.1 ships them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn((n, k), device="cuda", generator=g) / 10
    t = w.view(n // 32, 32, k // 32, 32)
    # spread block magnitudes over a few octaves, as real checkpoints do
    t = t * torch.exp2(torch.randint(-3, 4, (n // 32, 1, k // 32, 1), device="cuda", generator=g).float())
    s = torch.exp2(torch.ceil(torch.log2(t.abs().amax(dim=(1, 3)).clamp(min=1e-30) / 448)))
    q = (t / s[:, None, :, None]).to(FN).view(n, k)
    return q, s


def dequant_ckpt(q, s):
    n, k = q.shape
    return (q.float().view(n // 32, 32, k // 32, 32) * s[:, None, :, None]).view(n, k)


def formats(q, s):
    """All operand formats of one checkpoint tensor."""
    from aiter.ops.shuffle import shuffle_weight
    from sglang.srt.layers.quantization.mxfp8_block128_gfx942 import convert_ue8m0_block32_to_block128_fnuz

    q128, s128 = convert_ue8m0_block32_to_block128_fnuz(q, s)
    s1_w = shuffle_weight(q128, (16, 16))
    qb = q.view(torch.int8).clone()
    qb[qb == -128] = 0
    tri_b_w, tri_b_s = qb.view(FNUZ), (s * 2).contiguous()
    e8m0 = (torch.frexp(s)[1] + 126).to(torch.uint8)  # 2^(e-1) -> code e-1+127
    return {
        "s1_q": q128,
        "s1_w": s1_w,
        "s1_s": s128,
        "tri_b_w": tri_b_w,
        "tri_b_s": tri_b_s,
        "tri_a_w": q.view(torch.uint8),
        "tri_a_s": e8m0,
    }


def calc_diff(x, y):
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum()
    return float(1 - 2 * (x * y).sum() / denom) if denom > 0 else 0.0


def rel_l2(x, ref):
    x, ref = x.double(), ref.double()
    return float((x - ref).norm() / ref.norm())


# ---------------------------------------------------------------- byte models
def bytes_a16w8(m, n, k):
    kp = kpad(k)
    return n * kp + -(-n // 128) * (kp // 128) * 4 + m * k * 2 + m * n * 2


def bytes_a8w8_s1(m, n, k):
    """FlyDSL pf1 GEMM alone: FP8 W + FP32 W scales + FP8 X + FP32 1x128 X scales + BF16 out."""
    kp = kpad(k)
    return n * kp + -(-n // 128) * (kp // 128) * 4 + m * kp + m * (kp // 128) * 4 + m * n * 2


def bytes_quant_1x128(m, k):
    kp = kpad(k)
    return m * kp * 2 + m * kp + m * (kp // 128) * 4


def bytes_tri_b(m, n, k):
    """Triton 32x32 GEMM alone: FP8 W + FP32 32x32 scales + FP8 X + FP32 1x32 scales + BF16 out."""
    return n * k + (n // 32) * (k // 32) * 4 + m * k + m * (k // 32) * 4 + m * n * 2


def bytes_quant_1x32(m, k):
    return m * k * 2 + m * k + m * (k // 32) * 4


def bytes_tri_a(m, n, k):
    """aiter gemm_afp8wfp8 alone: FP8 W + E8M0 32x32 + FP8 X + E8M0 1x32 + BF16 out."""
    return n * k + (n // 32) * (k // 32) + m * k + m * (k // 32) + m * n * 2


# ---------------------------------------------------------------- timing
FLUSH = None


def flush_caches():
    global FLUSH
    if FLUSH is None:
        FLUSH = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    FLUSH.zero_()


def capture(launch, count, stream):
    """CUDA graph of `count` launches launch(i); warmed up on the capture stream
    first (aiter / FlyDSL split-K workspaces are allocated per stream)."""
    with torch.cuda.stream(stream):
        launch(0)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for i in range(count):
            launch(i)
    torch.cuda.synchronize()
    return g


def replay_us(g, count, cold=True):
    """Per-launch us of one replay of a `count`-launch graph (caches flushed first)."""
    if cold:
        flush_caches()
    g.replay()  # warm (instruction cache, clocks)
    if cold:
        flush_caches()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    g.replay()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) * 1e3 / count


class PowerSampler:
    """amd-smi socket power and mean GFX clock samples of one GPU in a thread."""

    def __init__(self, gpu):
        self.gpu = str(gpu)
        self.samples = []
        self.stop = threading.Event()
        self.thread = None

    def _run(self):
        while not self.stop.is_set():
            text = subprocess.run(
                ["amd-smi", "metric", "-g", self.gpu, "--clock", "--power"], capture_output=True, text=True
            ).stdout
            power = re.search(r"SOCKET_POWER:\s+([\d.]+)", text)
            clks = [float(c) for c in re.findall(r"GFX_\d+:\s+CLK:\s+([\d.]+) MHz", text)]
            if power and clks:
                self.samples.append((time.time(), float(power.group(1)), sum(clks) / len(clks)))
            time.sleep(0.05)

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def window(self, t0, t1):
        """(median W, median MHz, n) of the samples taken inside [t0, t1]."""
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return float("nan"), float("nan"), 0
        pw = sorted(x[1] for x in s)
        ck = sorted(x[2] for x in s)
        return pw[len(pw) // 2], ck[len(ck) // 2], len(s)


def physical_gpu():
    vis = os.environ.get("HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    return int(vis.split(",")[0])
