# DeepSeek-V4.1-Flash：trace 第 2 节的 dense FP8 GEMM 在 MI300X 上的 kernel 级复测

日期：2026-12-18。硬件：MI300X（gfx942，304 CU，750 W），单卡。

[deepseek_v4_dense_gemm_trace.md](deepseek_v4_dense_gemm_trace.md) 第 2 节的时间是在 MI325X 上采的 trace，不能直接和本机比较。本文在这台 MI300X 上按 kernel 重新测了两条路径：

- **旧路径**：trace 用的路径，其中 Triton 和 BF16 GEMM 都先在本机调过（第 2 节）。
- **新路径**：aiter 的 `gemm_a16w8_blockscale_bpreshuffle`。

两条路径用同一份权重。

## 0. 结论

旧路径的两个 GEMM 都在本机调过之后，每次 forward / 每个 decode step 的合计（µs）：

| 阶段 | 次数 | MI325X trace（参考） | 旧路径（本机调优后） | 新路径 | 加速 | 节省 |
|---|---|---:|---:|---:|---:|---:|
| Prefill 前段 L0–19，M = 4096 | 每次 forward | 33129.5 | 32744.3 | 22189.3 | **1.48x** | 10.56 ms |
| Prefill 尾段 L20–39，M = 32 | 每次 forward | 1959.8 | 1666.9 | 895.2 | **1.86x** | 0.77 ms |
| Decode，M = 8 | 每个 step | 2470.9 | 1728.3 | 679.1 | **2.55x** | 1.05 ms |

- 把整条调用放进一个 CUDA graph 测（第 4 节的“整条调用”），三段的加速分别是 1.46x、1.91x、2.62x，与上表一致。
- 旧路径调优的效果：在本机调优之前，旧路径三段的合计分别是 34591.8、1790.0、1876.6 µs；调优后降到上表的数，降幅 5.3%、6.9%、7.9%。
- 精度（相对精确结果的 L2 误差）：
  - 旧路径：2.3–2.4e-2，来自 1×32 FP8 激活量化。
  - 新路径 A16W8（M ≤ 64）：1.7e-3，不量化激活。
  - 新路径 A8W8（M = 4096）：2.6e-2，1×128 分组比 1×32 稍粗。

## 1. 范围与测法

### 1.1 比较的行

trace 第 2 节中能换成 aiter GEMM 的 5 个投影，3 个阶段共 14 行。

- 不含 O-A（wo_a 分组 GEMM，aiter 没有对应 kernel）。
- 不含共享专家（在 MegaMoE 里计算，不走 dense GEMM）。
- “次数”是每次 forward（prefill）或每个 step（decode）的调用次数，取自 trace 文档。

### 1.2 两条路径

| | M ≥ 64（prefill 前段） | M < 64（prefill 尾段、decode） |
|---|---|---|
| 旧路径 | aiter `per_group_quant_hip` 1×32 量化 → `_dequant_group_fp8_kernel` 反量化 → hipBLASLt BF16 GEMM（缓存的 BF16 权重） | aiter `per_group_quant_hip` 1×32 量化 → Triton `w8a8_block_fp8_matmul_triton` [32, 32]（含 split-K 归约） |
| 新路径 | aiter 1×128 量化 → 调优表选出的 A8W8 blockscale GEMM（本测试中都是 FlyDSL pf1） | FlyDSL A16W8 |

说明：

- 量化按要求用 aiter 的函数。aiter 没有 group-32 FP8 → BF16 的反量化 kernel，所以反量化用 trace 分支（[bozha1115/sglang@dsv41-flash-gfx942](https://github.com/bozha1115/sglang/tree/dsv41-flash-gfx942)，`f8d154d3d6`）里的 `_dequant_group_fp8_kernel`，也就是 trace 里那个 kernel。Triton GEMM 和它的调度函数也取自这个分支。
- 权重是合成的 UE8M0 32×32 checkpoint：E4M3FN，块最大值分布在 7 个 2 的幂上。新旧两条路径用同一份：
  - 旧路径：E4M3FN 按位当作 E4M3FNUZ 用，scale ×2（与分支相同）；M ≥ 64 时另存一份按块反量化的 BF16 权重。
  - 新路径：按 sglang `convert_ue8m0_block32_to_block128_fnuz` 的算法转成 128×128 FNUZ，再做 (16, 16) shuffle。
- 新路径在 aiter 中用到的两个 CP4 新形状——(N, K) = (32768, 1280) 和 (5120, 8192)——的 A8W8 和 A16W8 行，是本次新调的，在 aiter commit `70302984a`。

### 1.3 计时

- **每个 kernel 单独测**：量化、反量化、GEMM 各放进一个 CUDA graph，连续运行若干次，取每次调用的时间。
  - 每次调用读自己的一份权重，轮换的权重总量至少 1 GiB，保证权重不在缓存里。
  - 各 graph 交替运行 7 轮，取中位数。
  - 表中的“合计”是各 kernel 时间之和，与 trace 文档中“合计”的定义相同。
- **整条调用**：用同样的方法，把整条调用放进一个 graph 测，结果包含 kernel 之间的间隙。
- **没有用 eager 模式下 profiler 的 kernel 时长**：GPU 空闲时，几微秒的 kernel 会被测长到 2.5 倍（例如 A16W8 测出 11.7 µs，背靠背运行时是 4.7 µs），90 µs 左右的 GEMM 也会多出约 17 µs。

## 2. 旧路径在本机的调优

### 2.1 Triton GEMM（M < 64）

[tune_old_triton.py](scripts/tune_old_triton.py) 通过分支里的 `w8a8_block_fp8_matmul_triton` 计时，测法与第 1.3 节相同（CUDA graph、冷权重）。

- **搜索空间**：每个（形状, M）约 425 个配置。
  - 第一轮扫 tile、warps、split-K（1–32）和 swap-AB。
  - 第二轮在最好的 4 个配置上扫 num_stages、waves_per_eu、matrix_instr_nonkdim、kpack。
  - 最后扫 GROUP_M。
- **候选里还包括**：trace 分支自带的 MI325X 配置，以及之前在本机用热权重调出的配置。
- **选择标准**：在与量化后操作数的 FP32 GEMM 相差 1e-2 以内的配置中，选最快的。
- **结果**：配置在 [data/triton_mi300x/](data/triton_mi300x/)。

GEMM（含 split-K 归约）的单次时间，单位 µs：

| (N, K) | M | trace 的 MI325X 配置 | 之前的 MI300X 配置（热权重调出） | 本机调优 |
|---|---:|---:|---:|---:|
| (1792, 5120) | 8 | 9.87 | 11.49 | **9.66** |
| (8192, 1280) | 8 | 12.39 | 10.16 | **9.59** |
| (5120, 2048) | 8 | 10.36 | 12.34 | **10.18** |
| (4096, 1280) | 8 | 7.68 | 7.99 | **7.64** |
| (25600, 6144) | 8 | 92.55 | 95.97 | **78.84** |
| (1792, 5120) | 32 | 14.21 | 14.50 | **12.11** |
| (32768, 1280) | 32 | 25.87 | — | **24.55** |
| (5120, 8192) | 32 | 39.60 | — | **35.61** |
| (4096, 1280) | 32 | 11.96 | 11.06 | **10.09** |

### 2.2 hipBLASLt BF16 GEMM（M = 4096）

[tune_old_bf16.py](scripts/tune_old_bf16.py) 的流程：

1. 用 aiter 的 `hipb_findallsols` 列出每个形状全部约 1358 个 hipBLASLt solution。
2. 用 `hipb_mm` 逐个计时，测法与第 1.3 节相同。
3. 最快的 12 个，加上 torch 默认（`F.linear`）和 TunableOp 的选择，交替再测 7 轮，取最快的。

结果在 [data/bf16_mi300x.json](data/bf16_mi300x.json)，单位 µs：

| (N, K) | F.linear（默认启发式） | TunableOp 的选择 | 本机调优（solution） |
|---|---:|---:|---:|
| (1792, 5120) | 156.59 | 159.13 | **151.80**（197388） |
| (32768, 1280) | 641.43 | 627.69 | **619.07**（197683） |
| (5120, 8192) | 576.91 | 577.80 | **539.53**（197862） |
| (4096, 1280) | 86.20 | 83.15 | **79.57**（204387） |
| (25600, 6144) | 2325.98 | 2132.33 | **2132.33**（197862） |

- TunableOp（rotating buffer 1 GiB）自己测出的时间比上表低 25–30%：它每个候选只运行几十毫秒，而本文的测法是长时间背靠背运行，功耗墙下时钟更低。
- 两种测法下候选的排序也不同，有三个形状上 TunableOp 选出的 solution 并不比本测法下最快的好。所以表中按本测法挑选。TunableOp 的结果文件见 [data/tunableop_mi300x.csv](data/tunableop_mi300x.csv)。

## 3. 单次调用时间（µs，MI300X，旧路径已调优）

MI325X 一列是 trace 文档中的合计，只作参考。

**Prefill 前段，M = 4096**（旧：量化 + GEMM + 反量化；新：量化 + GEMM）

| 投影 | M×N×K | 次数 | MI325X | 旧 | 旧合计 | 新 | 新合计 | 加速 |
|---|---|---:|---:|---|---:|---|---:|---:|
| Q-A+KV | 4096×1792×5120 | 20 | 188.09 | 17.97 + 145.80 + 19.00 | 182.77 | 19.26 + 88.21 | 107.47 | 1.70x |
| Q-B | 4096×32768×1280 | 20 | 643.15 | 8.02 + 604.52 + 9.68 | 622.21 | 7.22 + 391.42 | 398.64 | 1.56x |
| O-B | 4096×5120×8192 | 20 | 573.52 | 35.24 + 522.79 + 33.79 | 591.81 | 35.45 + 420.76 | 456.21 | 1.30x |
| Index Q | 4096×4096×1280 | 6 | 95.83 | 5.99 + 79.85 + 6.23 | 92.07 | 6.37 + 53.10 | 59.47 | 1.55x |
| Engram WKV | 4096×25600×6144 | 2 | 2229.66 | 29.54 + 2069.95 + 28.53 | 2128.02 | 30.47 + 1262.61 | 1293.08 | 1.65x |

**Prefill 尾段，M = 32**（旧：量化 + GEMM（含 split-K 归约）；新：一个 A16W8 kernel）

| 投影 | M×N×K | 次数 | MI325X | 旧 | 旧合计 | 新 | 加速 |
|---|---|---:|---:|---|---:|---:|---:|
| Q-A+KV | 32×1792×5120 | 20 | 20.45 | 2.08 + 12.05 | 14.13 | 6.13 | 2.31x |
| Q-B | 32×32768×1280 | 20 | 28.36 | 2.18 + 24.08 | 26.26 | 18.38 | 1.43x |
| O-B | 32×5120×8192 | 20 | 41.96 | 2.23 + 34.69 | 36.93 | 18.30 | 2.02x |
| Index Q | 32×4096×1280 | 10 | 14.44 | 2.03 + 10.04 | 12.07 | 3.92 | 3.08x |

**Decode，M = 8**

| 投影 | M×N×K | 次数 | MI325X | 旧 | 旧合计 | 新 | 加速 |
|---|---|---:|---:|---|---:|---:|---:|
| Q-A+KV | 8×1792×5120 | 40 | 17.62 | 2.03 + 9.61 | 11.64 | 4.75 | 2.45x |
| Q-B | 8×8192×1280 | 40 | 16.11 | 2.05 + 9.48 | 11.54 | 4.36 | 2.65x |
| O-B | 8×5120×2048 | 40 | 18.14 | 1.98 + 10.11 | 12.08 | 4.50 | 2.68x |
| Index Q | 8×4096×1280 | 16 | 14.77 | 1.99 + 7.70 | 9.69 | 3.18 | 3.05x |
| Engram WKV | 8×25600×6144 | 2 | 79.90 | 2.35 + 79.12 | 81.47 | 42.02 | 1.94x |

## 4. 每次 forward / 每步的合计（µs）

| 阶段 | MI325X trace | 旧（调优前） | 旧（调优后） | 新 | 加速 | 整条调用：旧 / 新 / 加速 |
|---|---:|---:|---:|---:|---:|---|
| Prefill 前段 | 33129.5 | 34591.8 | 32744.3 | 22189.3 | 1.48x | 32640.3 / 22361.7 / 1.46x |
| Prefill 尾段 | 1959.8 | 1790.0 | 1666.9 | 895.2 | 1.86x | 1710.4 / 895.2 / 1.91x |
| Decode | 2470.9 | 1876.6 | 1728.3 | 679.1 | 2.55x | 1780.3 / 679.1 / 2.62x |

“调优前”指旧路径用 trace 分支的 MI325X Triton 配置和 torch 默认的 hipBLASLt 启发式，数据见 [data/trace_rows_mi300x_trace_configs.json](data/trace_rows_mi300x_trace_configs.json)。

## 5. 与 trace 对照时需要注意的几点

- **激活量化**：本文的旧路径用 aiter 的 1×32 量化，FP32 scale，约 2 µs。trace 中用的是 sglang 的 Triton 量化，在 MI325X 上约 4–5 µs。因此本文的旧路径比 trace 里的快。
- **decode 的 trace 时间偏大**：
  - trace 中的 decode 在 CUDA graph 里运行。graph 回放时，profiler 记录的 kernel 起止时间包含等待前一个 kernel 的时间。
  - 本机实测：同一组 kernel 在 graph 下按 profiler 起止时间相加，比整条调用的实际时间多出约 70%。
  - 所以 trace 中 decode 各分项（尤其是量化和 split-K 归约）偏大。
- **新路径中最弱的两行**：
  - Prefill 前段 O-B，1.30x：K = 8192，FlyDSL pf1 128×256。
  - Prefill 尾段 Q-B，1.43x：N = 32768，A16W8 要读 42 MB 权重，约 2.3 TB/s。

## 6. 复现

```bash
# 环境：trace 分支的 sglang 放在 PYTHONPATH 最前面（git clone -b dsv41-flash-gfx942
# https://github.com/bozha1115/sglang /tmp/sglang_bozha），aiter 为本仓库（分支
# gfx942-a16w8-blockscale-small-m），另加 FlyDSL
export PYTHONPATH=/tmp/sgl_env/site:/tmp/sglang_bozha/python:/tmp/aiter_pr8765:/tmp/flydsl_055:/tmp/pyhip_path
cd docs/dsv41_flash_gfx942/scripts

# 旧路径调优：Triton 配置（8 GPU，约 2 分钟）与 hipBLASLt solution（5 GPU，约 6 分钟）
python tune_old_triton.py --out ../data/triton_mi300x --gpus 0,1,2,3,4,5,6,7
python tune_old_bf16.py --out ../data/bf16_mi300x.json --tunableop ../data/tunableop_mi300x.csv --gpus 0,1,2,3,4

# 对比（单 GPU，约 3 分钟）
HIP_VISIBLE_DEVICES=0 python bench_trace_rows.py --json ../data/trace_rows_mi300x_tuned.json \
    --triton-configs ../data/triton_mi300x --triton-device AMD_Instinct_MI300X \
    --bf16-solutions ../data/bf16_mi300x.json
# 调优前（trace 的 MI325X Triton 配置、torch 默认 hipBLASLt）
HIP_VISIBLE_DEVICES=0 python bench_trace_rows.py --json ../data/trace_rows_mi300x_trace_configs.json
```
