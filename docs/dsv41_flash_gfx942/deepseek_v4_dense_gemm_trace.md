# DeepSeek-V4.1-Flash 在 gfx942 上的 Dense GEMM 分析（单卡）

数据来自 `prefill.pftrace`（7 轮）和 `decode.pftrace`（31 轮），只统计单卡 GPU kernel 时间，单位为 µs。模型为 [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)，代码对照 [bozha1115/sglang@dsv41-flash-gfx942](https://github.com/bozha1115/sglang/tree/dsv41-flash-gfx942)。逐次调用、时间戳和 kernel 全名见 [DSV41-gfx942.xlsx](./DSV41-gfx942.xlsx)。

| 阶段 | 层 | 每卡 M | 说明 |
|---|---|---:|---|
| Prefill 前段 | L0–19 | 4096 | 每次 forward 处理 1 个请求的 16384-token 分块，按 CP4 interleave 切分，每卡 4096 个 token、全部 64 个头；压缩器和 Index K 在 all-gather 后处理全长 16384 行 |
| Prefill 尾段 | L20–39 | 32 | decoder SWA bounded replay：L20 起只计算该分块最后 128 个 token（`SWA_WINDOW`），由 4 张卡平分，每卡 32 行 |
| Decode | L0–39 | 8 | batch 8；每卡 16 个头（decode attention TP = 4），O-B 后做 all-reduce |

**工作负载（由 trace 推断）**：

- **并行配置**：4 卡，TP4，prefill CP4（interleave）。依据是：
  - 进程名为 `ATTN_CP2_TP2`；
  - 通信 kernel 的模板参数为 4 卡；
  - LM Head 的词表分为 4 份。

  这与评测指南默认的 TP8 不同。
- **Prefill**：每个请求 32768 个 token，按 `CHUNKED_PREFILL_SIZE=16384` 分 2 个 chunk。7 轮依次为 A1、A2、B1、B2、C1、C2、D1。
  - 奇数轮带 16384 的前缀，c4 压缩 KV 长度从 4096 翻倍到 8192。
  - 每轮只采样 1 次，batch 为 1。
- **Decode**：每步 batch 为 8，31 步中都没有 prefill。`alloc_decode_kernel` 在图外以 `[(bs,)]` 启动，每步 8 个 WG，说明 8 是真实请求数，而不是 CUDA graph 的 padding。
- **两份 trace 来自两次独立启动的服务**：两者的进程名都是 `sglang::scheduler_ATTN_CP2_TP2`，但 PID 不同。
  - decode trace 的 PID 为 2560056，先采集；prefill trace 的 PID 为 2569784，约 177 s 后采集。
  - 因此，prefill 的 batch 1 与 decode 的 batch 8 不是同一时刻、同一批请求的数据。
- **为什么 prefill 每次只有 1 个请求，decode 却能有 8 个**：
  - 每次 prefill forward 最多处理 16384 个 token，一个 32K 请求需要 2 次 forward。
  - 未设置 `prefill_decode_interval` 时，SGLang 优先执行 prefill；已完成 prefill 的请求会在 running batch 中等待。
  - 以并发 8 为例：GPU 会先连续执行 16 个 prefill chunk，之后每个 decode step 同时处理这 8 个请求。

**尾段为什么只算 128 个 token**：

- KV 源层只有 L2、8、14、20。L21–39 不再生成自己的压缩 KV，而是复用 L20 的压缩 KV 和 top-k；每层自身只保留窗口为 128 的 SWA KV。
- 因此，在一个分块中，只有最后 128 个 token 的后半段输出会被用到：它们写入 SWA KV 供后续 token 使用，最后一个 token 还要计算 logits。
- 其余 token 跳过 L20–39 后结果不变。为了让所有行都写入压缩 KV，L20 的压缩器、Index K 和 mHC 源端投影仍在切换到尾段前按全长执行。

## 1. 结论

- **主注意力四个投影（Q-A+KV、Q-B、O-A、O-B）的单层合计**：Prefill 前段 **1836.03 µs**，Prefill 尾段 **115.94 µs**，Decode **61.90 µs**。Decode 中独立的激活量化共 **14.76 µs**，占 **23.8%**。
- **权重量化**：checkpoint 中的 dense 投影大多是 FP8 E4M3，按 32×32 分块，scale 为 UE8M0。例外是压缩器、Index K、Index W、Router 和 LM Head 为 BF16，mHC 投影为 FP32。路由专家为 FP4，不属于 dense GEMM。
- **gfx942 上的执行路径取决于 M**：
  - M ≥ 64（Prefill 前段）：激活先做 FP8 group 量化，再反量化回 BF16，最后调用 hipBLASLt BF16 GEMM。数值上保留 FP8 量化，但实际计算是 BF16。
  - M < 64（Prefill 尾段、Decode）：调用 Triton W8A8 block-FP8 GEMM。Q-A+KV、O-B 和 Decode 的 Index Q 另有 split-K 归约。
  - O-A 在所有阶段都走 BF16 分组 GEMM，没有在线量化。小 M 的 BF16 投影（Router、Index W）走 GEMV。
- **融合情况**：
  - Q-A 与 KV 合并成一次 GEMM（N = 1280 + 512）；压缩器的 KV 与 Gate 也合并成一次。
  - mHC 投影在 Prefill 尾段和 Decode 中融合进 `_hc_boundary_partial` 与 `_rmsnorm_ptq_sinkhorn`。
  - 共享专家与路由专家都由 MegaMoE（`mega_moe_tp_gfx942`）计算，三个阶段的执行方式不同：
    - Prefill 前段：在 MegaMoE 侧流上，用 preshuffle FP8 GEMM 单独计算本卡的行。
    - Prefill 尾段：并入 stream Gate/Up 和 Down kernel。
    - Decode：并入整层单 kernel `a8w4_decode_fused_h_ar`。

    详见第 2 节。
- **全阶段合计**：
  - Decode 每步：40 层 dense GEMM 加 LM Head 共 **4691.5 µs**（约 4.69 ms），其中独立激活量化 **676.7 µs**。该合计包含 Router、mHC、索引和 Engram，不含融合 MoE kernel（66.72 µs/层）。
  - Prefill：前段与尾段分别为 **46031.6 µs** 和 **3472.3 µs**，均不含共享专家与 MoE。
- **有两处时间主要是等待，不能算作 GEMM 或量化开销**：
  - Prefill 的 `a8w4_shared_mid_swiglu`：中位 27.24 µs。常驻的路由 Gate/Up 会占满全部 CU，它要等 Gate/Up 结束才能执行，因此在部分层被拉长到约 1.3 ms。
  - Prefill 尾段的 `a8w4_quant_ag_sort_det`：最小 12.10 µs，中位 1207.69 µs，主要是跨卡 all-gather 等待。

## 2. FP8 32×32 block 权重的 GEMM（每次调用）

本节列出 checkpoint 中权重为 FP8 E4M3、按 32×32 分块并使用 UE8M0 scale 的 dense 投影，包括 wq_a、wkv、wq_b、wo_a、wo_b、indexer.wq_b、engram.wkv，以及共享专家的 w1、w2、w3。

- M、N、K 均为本卡尺寸；时间为每次调用的均值，单位 µs。
- 合计 = GEMM + 激活量化 + 反量化或 split-K 归约。若某层调用 2 次，表中仍是单次调用的时间。

运算时的权重和激活格式：

- **权重**：加载时，FP8 权重从 e4m3fn 规范化为 gfx942 使用的 e4m3fnuz，scale 同时 ×2。
  - 开启 `SGLANG_OPT_HIP_BLOCK_FP8_BF16` 后，还会缓存一份按 32×32 块反量化的 BF16 权重。所有 scale 都是 2 的幂，所以这次反量化无损。
  - M ≥ 64 时使用 BF16 副本，走 hipBLASLt；M < 64 时仍使用原始 FP8 权重，走 Triton。
  - O-A 的权重在加载时直接转为 BF16，各阶段都没有在线量化。
- **激活**：由 `_per_token_group_quant_8bit_colmajor_multi` 从 BF16 量化为 FP8 e4m3fnuz，每 1×32 个元素一组，scale 为 UE8M0（2 的幂）。
  - Prefill 前段量化后，立即由 `_dequant_group_fp8_kernel` 反量化回 BF16。这一步只起数值舍入作用，表中单列反量化时间。

### 2.1 Prefill 前段 L0–19（M = 4096）

| 投影 | 出现层（每层次数） | M | N | K | GEMM kernel（×WG） | 运算时 weight | 运算时激活 | GEMM | 激活量化 | 反量化 | 合计 |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| Q-A + KV（wq_a + wkv） | 每层（1） | 4096 | 1792 | 5120 | hipBLASLt BF16 `MT128x96x128` ×602 | BF16（FP8 按 32×32 块反量化的缓存） | FP8 group-32 量化 → 反量化回 BF16 | 145.05 | 23.24 | 19.80 | **188.10** |
| Q-B（wq_b） | 每层（1） | 4096 | 32768 | 1280 | hipBLASLt BF16 `MT192x256x64` ×2736 | BF16（FP8 按 32×32 块反量化的缓存） | FP8 group-32 量化 → 反量化回 BF16 | 626.16 | 8.85 | 8.14 | **643.15** |
| O-A（wo_a，分组） | 每层（1） | 4096 | 8 组 × 1024 | 4096 | hipBLASLt BF16 `MT256x224x64` ×608 | BF16（加载时反量化） | BF16，无量化 | 431.25 | — | — | **431.25** |
| O-B（wo_b） | 每层（1） | 4096 | 5120 | 8192 | hipBLASLt BF16 `MT320x224x64` ×304 | BF16（FP8 按 32×32 块反量化的缓存） | FP8 group-32 量化 → 反量化回 BF16 | 514.89 | 31.70 | 26.93 | **573.53** |
| Index Q（indexer.wq_b） | L2、8、14（2） | 4096 | 4096 | 1280 | hipBLASLt BF16 `MT256x224x64` ×304 | BF16（FP8 按 32×32 块反量化的缓存） | FP8 group-32 量化 → 反量化回 BF16 | 81.13 | 7.68 | 7.02 | **95.82** |
| Engram WKV（engram.wkv） | L1、L14（1） | 4096 | 25600 | 6144 | hipBLASLt BF16 `MT256x192x64` ×2200 | BF16（FP8 按 32×32 块反量化的缓存） | FP8 group-32 量化 → 反量化回 BF16 | 2176.73 | 32.30 | 20.63 | **2229.66** |
| 共享专家 Gate+Up（w1 + w3） | 每层（1），MegaMoE 侧流 ᵃ | 4096 | 4608 | 5120 | FlyDSL preshuffle FP8 GEMM `kernel_gemm_0` ×768（tile 128×192×128） | FP8 e4m3fnuz，**逐行量化**：每个输出通道（整行 K = 5120）一个 2 的幂 f32 scale，由 32×32 块 scale 折算；使用完整共享专家权重 ᵃ | FP8 逐行（`row_quant_fp8_0`，scale = 行 amax / 240） | 179.15 | 17.22 | — | **196.37** |
| 共享专家 Down（w2） | 每层（1），MegaMoE 侧流 ᵃ | 4096 | 5120 | 2304 | FlyDSL preshuffle FP8 GEMM `kernel_gemm_0` ×1280（tile 128×128×128） | FP8 e4m3fnuz，**逐行量化**：每个输出通道（整行 K = 2304）一个 2 的幂 f32 scale，由各卡切片拼接后重新折算；使用完整共享专家权重 ᵃ | FP8 逐行（`a8w4_shared_mid_swiglu`：SwiGLU 后逐行量化）ᵇ | 690.74 | 27.24（中位，含 SwiGLU）ᵇ | — | 717.98 ᵇ |

每次 forward（20 层，另含 Index Q 6 次、Engram 2 次；不含副 stream 上的共享专家）合计 **41754.9 µs**：GEMM 39187.5，激活量化 1386.6（3.3%），反量化 1180.8（2.8%）。

### 2.2 Prefill 尾段 L20–39（M = 32）

| 投影 | 出现层（每层次数） | M | N | K | GEMM kernel（×WG） | 运算时 weight | 运算时激活 | GEMM | 激活量化 | split-K 归约 | 合计 |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| Q-A + KV（wq_a + wkv） | 每层（1） | 32 | 1792 | 5120 | Triton `_w8a8_block_fp8_matmul_hopper` ×448 + `_reduce_block_fp8_split_k` ×224 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 11.83 | 4.32 | 4.30 | **20.45** |
| Q-B（wq_b） | 每层（1） | 32 | 32768 | 1280 | Triton `_w8a8_block_fp8_matmul` ×512 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 23.98 | 4.38 | — | **28.36** |
| O-A（wo_a，分组） | 每层（1） | 32 | 8 组 × 1024 | 4096 | hipBLASLt BF16 `MT16x32x256` ×512 | BF16（加载时反量化） | BF16，无量化 | 25.17 | — | — | **25.17** |
| O-B（wo_b） | 每层（1） | 32 | 5120 | 8192 | Triton `_w8a8_block_fp8_matmul_hopper` ×640 + `_reduce_block_fp8_split_k` ×640 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 33.49 | 4.14 | 4.33 | **41.96** |
| Index Q（indexer.wq_b） | L20、24、28、32、36（2） | 32 | 4096 | 1280 | Triton `_w8a8_block_fp8_matmul` ×512 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 9.99 | 4.45 | — | **14.44** |
| 共享专家 Gate+Up（并入 MegaMoE stream kernel） | 每层（1） | 32（逻辑） | 4608 | 5120 | `a8w4_gateup_stream_sh_q_h_swiglu` ×3600（含路由专家） | FP8 e4m3fnuz，**逐行量化**：每个输出通道（整行 K = 5120）一个 2 的幂 f32 scale；本卡 `I` 切片，按 stream kernel 预排 ᶜ | x：FP8 逐行（入口量化）ᶜ | 101.78 | 最小 12.10，中位 1207.69 ᶜ | — | — |
| 共享专家 Down（并入 MegaMoE stream kernel） | 每层（1） | 32（逻辑） | 5120 | 2304 | `a8w4_down_stream_h_bm32_sh_g128` ×4000（含路由专家） | FP8 e4m3fnuz，**逐行量化**：每个输出通道在每张卡的 `I` 切片（K = 576）内各一个 2 的幂 f32 scale，即每行 4 个；按 stream kernel 预排 ᶜ | mid：FP8，每 1×128 组一个 scale ᶜ | 116.24 | 融合 ᶜ | — | — |

每次 forward（20 层，另含 Index Q 10 次；不含与路由专家同核的共享专家）合计 **2463.3 µs**：GEMM 1989.2，激活量化 301.4（12.2%），split-K 归约 172.7（7.0%）。

### 2.3 Decode L0–39（M = 8）

| 投影 | 出现层（每层次数） | M | N | K | GEMM kernel（×WG） | 运算时 weight | 运算时激活 | GEMM | 激活量化 | split-K 归约 | 合计 |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| Q-A + KV（wq_a + wkv） | 每层（1） | 8 | 1792 | 5120 | Triton `_w8a8_block_fp8_matmul_hopper` ×448 + `_reduce_block_fp8_split_k` ×56 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 7.79 | 4.96 | 4.87 | **17.62** |
| Q-B（wq_b） | 每层（1） | 8 | 8192 | 1280 | Triton `_w8a8_block_fp8_matmul` ×512 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 11.23 | 4.88 | — | **16.11** |
| O-A（wo_a，分组） | 每层（1） | 8 | 2 组 × 1024 | 4096 | hipBLASLt BF16 `MT32x16x256` ×256 | BF16（加载时反量化） | BF16，无量化 | 10.04 | — | — | **10.04** |
| O-B（wo_b） | 每层（1） | 8 | 5120 | 2048 | Triton `_w8a8_block_fp8_matmul_hopper` ×640 + `_reduce_block_fp8_split_k` ×160 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 7.90 | 4.92 | 5.32 | **18.14** |
| Index Q（indexer.wq_b） | L2、8、14、20、24、28、32、36（2） | 8 | 4096 | 1280 | Triton `_w8a8_block_fp8_matmul_hopper` ×512 + `_reduce_block_fp8_split_k` ×128 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 5.14 | 4.75 | 4.88 | **14.78** |
| Engram WKV（engram.wkv） | L1、L14（1） | 8 | 25600 | 6144 | Triton `_w8a8_block_fp8_matmul` ×1600 | FP8 e4m3fnuz + 32×32 块 scale | FP8 e4m3fnuz，1×32 group | 74.78 | 5.12 | — | **79.90** |
| 共享专家 Gate+Up + Down（并入 MegaMoE 整层单 kernel） | 每层（1） | 8（逻辑） | 4608 / 5120 | 5120 / 2304 | `a8w4_decode_fused_h_ar` ×2432（含路由专家与 all-reduce） | FP8 e4m3fnuz，**逐行量化**：Gate+Up 的每个输出通道（整行 K = 5120）一个 2 的幂 f32 scale；Down 的每个输出通道在每张卡的 `I` 切片（K = 576）内各一个，即每行 4 个；按 kernel 预排 ᶜ | x 与 mid：FP8 逐行，在 kernel 内量化 ᶜ | 66.72 | 融合，不可拆 ᶜ | — | — |

每个 decode step（40 层，另含 Index Q 16 次、Engram 2 次；不含 MoE）合计 **2872.3 µs**：GEMM 1710.1，激活量化 676.7（23.6%），split-K 归约 485.5（16.9%）。

共享专家与路由专家都由 MegaMoE 层计算（[luocheng25/aiter@mega-tp-w2h-v3](https://github.com/luocheng25/aiter/tree/luocheng/mega-tp-w2h-v3/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942) 的 `mega_moe_tp_gfx942`，kernel 前缀为 `a8w4_`）。

- **调用约定**：MegaMoE 的入口只接受 BF16 `x`。路由表有 `TOPK + 1` 列，最后一列是共享专家，id = `E` = 384，权重为 `topk_weights[:, -1]`。
- **按档选择形态**：MegaMoE 按批大小分档，共享专家在不同档中的执行形态不同，对应本 trace 的三段：

| 阶段 | MegaMoE 档 | 共享专家形态 | 对应 kernel |
|---|---|---|---|
| Prefill 前段（DP，`M_r` = 4096） | prefill 档（Flash DP `M_r` ≥ 1121） | **本地**：每卡用完整的共享专家权重，只计算本卡的行，在侧流上与入口并行 | `row_quant_fp8_0` → preshuffle FP8 GEMM → `a8w4_shared_mid_swiglu` → preshuffle FP8 GEMM |
| Prefill 尾段（DP，`M_r` = 32） | stream 档（Flash DP `M_r` 5–1120） | **并进 routed**：作为 expert `E` 的 ⌈M/BM⌉ 个块，并入流式 Gate/Up 与 Down | kernel 名中的 `_sh`：`a8w4_gateup_stream_sh_…`、`a8w4_down_stream_…_sh_…` |
| Decode（AR，M = 8） | decode 档（Flash AR M 1–16） | **混合**：作为最后一列路由，并入整层单 kernel 的 Gate/Up 任务和 Down WG | `a8w4_decode_fused_h_ar`，同时包含路由专家和跨卡 all-reduce |

**共享专家的数据类型与 kernel 来源**（Flash TP4，每卡 `I` = 576；依据 MegaMoE 的 `weights.py`、`common.py` 和 `mega_moe_tp_gfx942.py`）：

| 项目 | Prefill 前段（本地） | Prefill 尾段（并进 routed） | Decode（混合） |
|---|---|---|---|
| checkpoint 原始类型 | 三段相同：w1、w3 为 FP8 E4M3FN [2304, 5120]，w2 为 FP8 E4M3FN [5120, 2304]；scale 为 E8M0，按 32×32 分块 | 同左 | 同左 |
| HBM 中的权重 | `_shared_full`：完整 w1 [4608, 5120] + 完整 w2 [5120, 2304]，(16, 16) shuffle，约 33.8 MiB。只有 ag_rs 实例持有 | `shared_w1_s`：本卡 w1 切片 [1152, 5120] 的 stream 预排，约 5.6 MiB；`_sw2s`：本卡 1280 行 × 2304 的 stream 预排，约 2.8 MiB | `shared_w1`：本卡 w1 切片 [1152, 5120]，(16, 16) shuffle，约 5.6 MiB；`_sw2d`：本卡 1280 行 × 4 片 × 640，约 3.1 MiB |
| 权重数值格式 | 三段相同：FP8 E4M3FNUZ，**逐行量化**，即每个输出通道（整行 K）一个 2 的幂 f32 scale，不是每 32 个 K 一个；由 checkpoint 的 32×32 块 scale 折算 | 同左；Down 的权重按卡的 `I` 切片（K = 576）各带一份行 scale | 同左 |
| x 的量化 | `row_quant_fp8_0`：逐 token FP8 E4M3FNUZ，整行（K = 5120）一个 scale = 行 amax / 240，不是 1×32 分组 | 在入口 `a8w4_quant_ag_sort_det` 内逐 token 量化，规则相同 | 在 `a8w4_decode_fused_h_ar` 内逐 token 量化，规则相同 |
| mid 的量化 | `a8w4_shared_mid_swiglu`：BF16 gate/up → f32 限幅 SwiGLU → 逐行 FP8；路由权重乘进行 scale | 与路由专家相同：f32 SiLU → FP8，每卡 `I` 切片按 1×128 分组 | Down WG 把收到的每片 f32 mid 逐行量化为 FP8 |
| GEMM 计算 | FP8 × FP8 MFMA，f32 累加；收尾乘权重行 scale × 激活行 scale，输出 BF16 | FP8 × FP8 MFMA；共享块直接读预排的 FP8，不经过 FP4 解码 | 同左 |
| GEMM kernel | AITER 已有的 FlyDSL preshuffle GEMM（`flydsl_preshuffle_gemm_a8`，`kernel_gemm_0`） | MegaMoE 的 `a8w4_gateup_stream_sh_q_h_swiglu`、`a8w4_down_stream_h_bm32_sh_g128` 中的共享计算体 | MegaMoE 的 `a8w4_decode_fused_h_ar` |
| 是否 MegaMoE 新写 | GEMM 不是：上游 ROCm/aiter 在 #2546（2026-04）中加入了 `kernels/preshuffle_gemm.py`；MegaMoE 只新增 `SHARED_GEMM` tile 表。`row_quant_fp8` 和 `a8w4_shared_mid` 是新写的 | 是 | 是 |

- **建层转换**：由 `_shared_rows` 完成，32×32 块 scale 不保留。
  - 先把块 scale 乘进元素，再按行折成一个 2 的幂 scale：s = 2^⌈log2(行 max / 448)⌉。
  - 元素按 RNE 转为 E4M3FN，再按位当作 E4M3FNUZ 使用，scale ×2，−0 改为 +0。
  - 构造完整副本时，`whole_shared` 拼接各卡 w2 切片的列，并重新按行折成一个 scale。
  - 以上转换只有落入非正规数的元素会损失精度。
  - **实测**：用 HF checkpoint 中 L2、L21、L39 的共享专家按同样算法转换。
    - 同一行内各块 scale 的指数差最大为 3–4，中位数为 1。
    - 不精确元素占非零元素的 0.0003%–0.0015%，被舍入为 0 的元素不超过 0.0002%。
    - 相对 Frobenius 误差为 0.7–2.3 × 10⁻⁷，可视为无损。
- **GEMM kernel**：FlyDSL preshuffle GEMM 只在收尾阶段乘“A 的逐行 scale × B 的逐列 scale”，不支持 K 方向的分组 scale，所以共享专家权重必须先折成逐行 scale。trace 中的属性也与该 kernel 一致：
  - Gate+Up（kernel_id 7623）和 Down（7630）是两个编译实例，未显式命名，FlyDSL 回退为 `kernel_gemm_0`。
  - 两者的 WG 都是 256 线程（4 wave）。LDS 都是 32 KiB，正好等于 A tile 128×128 FP8 的两级缓冲。
  - VGPR/AGPR 分别为 64/128 和 24/152。
- **与普通 dense 投影的区别**：普通投影使用 32×32 块权重 scale + 1×32 分组激活 scale（UE8M0）。共享专家在 MegaMoE 中使用逐行激活 scale × 逐通道权重 scale，也就是 PTPC。

ᵃ Prefill 前段的“本地”形态：
  - **执行位置**：这两个 GEMM 是 MegaMoE 在侧流上发出的步骤，使用通用的 FlyDSL preshuffle FP8 GEMM（`flydsl_preshuffle_gemm_a8`，未命名时 FlyDSL 回退为 `kernel_gemm_<id>`），不是路由专家使用的 `a8w4_*` kernel。
  - **tile 与 WG 数**：tile 由 `SHARED_GEMM[(N, K)]` 查表，与 trace 一致：(4608, 5120) 用 128×192×128，32 × 24 = 768 WG；(5120, 2304) 用 128×128×128，32 × 40 = 1280 WG。
  - **权重**：checkpoint 的 E4M3FN 按位当作 E4M3FNUZ 使用，scale ×2。32×32 块的 E8M0 scale 折算为每行一个 2 的幂 scale；除落入 E4M3FN 非正规数的元素外，转换无损。
  - **权重来源**：各卡的 `I` 切片在建层时 all-gather，拼成完整权重，每层每卡约 33.8 MiB。
  - **激活**：`row_quant_fp8_0` 在主 stream 上逐行量化本卡的 `x`，scale = 行 amax / 240。路由专家入口 `a8w4_quant_ag_pq_head` 与共享专家共用这份 FP8 数据。
  - **同步**：结果在 Y 之前汇合，并在 f32 中逐列加到输出上。

ᵇ 共享专家 Down：
  - **中间步**：`a8w4_shared_mid_swiglu` 对 gate/up 做限幅 SwiGLU，再逐行量化为 FP8，并把共享专家的路由权重乘进行 scale。因此“激活量化”列包含 SwiGLU。
  - **SwiGLU 被拉长的原因**：MegaMoE 文档说明，常驻的路由 Gate/Up 一开始就占满全部 CU，中间步要等它结束才能执行。因此，在 L7、12、13、15、17–19，这个 kernel 被拉长到约 1.3 ms，均值为 551.63 µs，表中改用中位数 27.24 µs。
  - **Down GEMM 的耗时**：它按设计等待路由的行 tile 切分完成后才发出，并与路由列组 0 的 Down 并行。690.74 µs 中包含资源竞争。
  - **合计口径**：合计 = GEMM 均值 + 中间步中位数。

ᶜ 尾段和 Decode 中，共享专家与路由专家（FP4）在同一个 `a8w4_*` kernel 中执行，表中时间包含路由专家，不能归给共享专家。
  - **共享专家权重**：同样转换为 FP8 E4M3FNUZ 加每行 scale，再按读取它的 kernel 预排；计算时直接作为 MFMA 操作数，不需要 FP4 解码。
  - **尾段**：入口 `a8w4_quant_ag_sort_det` 同时完成 `x` 的逐行量化、跨卡 all-gather 和确定性排序，中位数主要是跨卡等待。`mid` 按每卡 `I` 切片的 1×128 组量化，并入 Gate/Up 的收尾。
  - **Decode**：`x` 在 `a8w4_decode_fused_h_ar` 内逐行量化，`mid` 也在该 kernel 内按片逐行量化，因此量化时间无法单独拆出。

### 2.4 gfx942 上哪些 FP8 GEMM 支持 32 粒度的 scale

| kernel | scale 粒度 | gfx942 | 说明 |
|---|---|---|---|
| SGLang Triton `_w8a8_block_fp8_matmul`（含 `_hopper` split-K 变体） | 激活 1×32 + 权重 32×32 | 支持 | 本 trace 尾段和 Decode 的 dense 投影使用它。M ≥ 64 时，SGLang 认为它比 BF16 hipBLASLt 慢 1.5–5 倍，因此 Prefill 前段改为 BF16 |
| AITER Triton `gemm_a8w8_blockscale_group32` | 1×32 / 32×32 E8M0 | 不支持 | 代码断言要求 gfx950，并且只接受 E4M3FN |
| AITER FlyDSL `gemm_a8w8_mxfp8` / `bmm_a8w8_mxfp8` | 1×32 / 32×32 / 128×128 | 不支持 | 只注册了 gfx950 和 gfx1250 |
| AITER OPUS `bmm_a8w8_mxscale` | 1×32 / 32×32 / 128×128 | 不支持 | 仅限 gfx950 |
| AITER CK `gemm_a8w8_blockscale`（含 bpreshuffle） | 激活 1×128 + 权重 128×128 | 支持，但只有 128 粒度 | |
| AITER FlyDSL blockscale（gfx942 kernelId 2/3） | `x_scale [M, K/128]` + 权重 128×128 | 支持，但只有 128 粒度 | |
| AITER FlyDSL preshuffle GEMM（共享专家使用） | 逐 token × 逐通道（PTPC） | 支持 | 需要先把 32×32 块 scale 折成逐行 scale，MegaMoE 就是这样做的 |

因此在 gfx942 上，AITER 没有能直接使用 32×32 块 scale 的 FP8 GEMM；只有 SGLang 的 Triton block-FP8 kernel 可以直接计算。SGLang 处理 wo_a 时也遇到同样的问题，注释原文是：“32x32 e8m0 blocks, which no gfx942 GEMM consumes, so it is dequantized to bf16 at load”。
- 默认情况下，SGLang 在加载时把 wo_a 反量化为 BF16，这也是本 trace 中 O-A 使用 BF16 的原因。
- 只有开启 `SGLANG_GFX942_FP8_WO_A`（默认关闭）时，prefill 才会按输出通道重新量化，并走逐行 scale 的 FP8 GEMM。这与 MegaMoE 处理共享专家的方法相同。

## 3. Dense GEMM 一览：权重量化、融合与 gfx942 算子

每个阶段单元格第一行为本卡 GEMM 尺寸 **M × N × K**（M 为行数/token 数，N 为输出维，K 为归约维），第二行为 gfx942 上的执行方式。`2 × (…)` 表示每层调用 2 次，`8 组 × (…)` 表示分组 GEMM。

| 投影 | 出现层 | 权重（checkpoint） | 融合情况 | Prefill 前段 L0–19 | Prefill 尾段 L20–39 | Decode L0–39 |
|---|---|---|---|---|---|---|
| Q-A + KV（wq_a + wkv） | 每层 | FP8 | 两个投影合并为一次 GEMM | 4096 × 1792 × 5120<br>GQ → DQ → BF16 GEMM | 32 × 1792 × 5120<br>GQ → FP8-H + 归约 | 8 × 1792 × 5120<br>GQ → FP8-H + 归约 |
| Q-B（wq_b） | 每层 | FP8 | 独立 | 4096 × 32768 × 1280<br>GQ → DQ → BF16 GEMM | 32 × 32768 × 1280<br>GQ → FP8 | 8 × 8192 × 1280<br>GQ → FP8 |
| O-A（wo_a） | 每层 | FP8，加载时转 BF16 | 独立分组 GEMM | 8 组 × (4096 × 1024 × 4096)<br>BF16 分组 GEMM，无量化 | 8 组 × (32 × 1024 × 4096)<br>BF16 分组 GEMM，无量化 | 2 组 × (8 × 1024 × 4096)<br>BF16 分组 GEMM，无量化 |
| O-B（wo_b） | 每层 | FP8 | 独立 | 4096 × 5120 × 8192<br>GQ → DQ → BF16 GEMM | 32 × 5120 × 8192<br>GQ → FP8-H + 归约 | 8 × 5120 × 2048<br>GQ → FP8-H + 归约 |
| Engram WKV | L1、L14 | FP8 | 独立，不含查表和门控 | 4096 × 25600 × 6144<br>GQ → DQ → BF16 GEMM | — | 8 × 25600 × 6144<br>GQ → FP8 |
| 压缩器 KV + Gate | L2、L8、L14 | BF16 | wkv 与 wgate 合并 | 16384 × 1024 × 5120<br>BF16 GEMM，FP32 输出 | — | 8 × 1024 × 5120<br>BF16 GEMM，FP32 输出 |
| 压缩器 KV | L20 | BF16 | 独立，L20 没有 wgate | 16384 × 512 × 5120<br>BF16 GEMM（尾段切换前执行） | — | 8 × 512 × 5120<br>BF16 GEMM |
| Index K（indexer.wk） | L2、L8、L14、L20 | BF16 | 独立 | 16384 × 128 × 512<br>BF16 GEMM | — | 8 × 128 × 512<br>BF16 GEMM |
| Index Q（indexer.wq_b） | L2、8、14、20、24、28、32、36 | FP8 | 独立，每个索引层调用 2 次 | 2 × (4096 × 4096 × 1280)<br>GQ → DQ → BF16 GEMM | 2 × (32 × 4096 × 1280)<br>GQ → FP8 | 2 × (8 × 4096 × 1280)<br>GQ → FP8-H + 归约 |
| Index W（weights_proj） | 同上 | BF16 | 独立，每个索引层调用 2 次 | 2 × (4096 × 32 × 5120)<br>BF16 GEMM | 2 × (32 × 32 × 5120)<br>GEMV + BF16 GEMM | 2 × (8 × 32 × 5120)<br>GEMV ×2 + 缩放归约 |
| Router（gate） | 每层 | BF16 | 独立 | 4096 × 384 × 5120<br>BF16 GEMM | 32 × 384 × 5120<br>GEMV + gate | 8 × 384 × 5120<br>GEMV + gate |
| 共享专家 Gate+Up（w1、w3） | 每层 | checkpoint：FP8 + 32×32 块 scale<br>运行时：FP8 **逐行量化**，每个输出通道一个 2 的幂 scale | 由 MegaMoE 计算：前段在侧流上单独执行；尾段和 Decode 并入路由专家 kernel | 4096 × 4608 × 5120<br>逐行量化 → preshuffle FP8 GEMM `kernel_gemm_0` | 32 × 4608 × 5120（逻辑）<br>并入 MegaMoE stream kernel | 8 × 4608 × 5120（逻辑）<br>并入 MegaMoE 整层单 kernel |
| 共享专家 Down（w2） | 每层 | checkpoint：FP8 + 32×32 块 scale<br>运行时：FP8 **逐行量化**，每个输出通道一个 2 的幂 scale；尾段和 Decode 按卡的 `I` 切片分别取 scale | 同上 | 4096 × 5120 × 2304<br>SwiGLU + 逐行量化 → preshuffle FP8 GEMM `kernel_gemm_0` | 32 × 5120 × 2304（逻辑）<br>并入 MegaMoE stream kernel | 8 × 5120 × 2304（逻辑）<br>并入 MegaMoE 整层单 kernel |
| mHC 投影（hc_attn_fn、hc_ffn_fn） | 每层 2 次，L20 另加 1 次 | FP32 | 前段独立；尾段和 Decode 融合 | 2 × (4096 × 24 × 20480)<br>BF16 输入 GEMM，FP32 输出 | 2 × (32 × 24 × 20480)<br>融合 kernel | 2 × (8 × 24 × 20480)<br>融合 kernel |
| LM Head（head） | 层外 | BF16 | 独立 | — | 1 × ≈32320 × 5120<br>BF16 GEMM | 8 × ≈32320 × 5120<br>BF16 GEMM |

缩写说明：

- **GQ**：`_per_token_group_quant_8bit_colmajor_multi`，按 32 个元素分组的 FP8 激活量化，scale 为 UE8M0。
- **DQ**：`_dequant_group_fp8_kernel`，把量化后的激活还原为 BF16。
- **BF16 GEMM**：hipBLASLt `Cijk_*_BBS_*`；FP32 输出时为 `Cijk_*_BSS_*`。
- **FP8** 与 **FP8-H**：分别是 Triton `_w8a8_block_fp8_matmul` 和 `_w8a8_block_fp8_matmul_hopper`。
- **归约**：`_reduce_block_fp8_split_k`。
- **GEMV**：`_router_gemv_split_k_kernel`；**gate**：`_router_gate_kernel`；**缩放归约**：`_reduce_scale_bf16_kernel`。
- **MegaMoE kernel**：
  - 尾段（stream 档）依次为 `a8w4_quant_ag_sort_det`、`a8w4_gateup_stream_sh_q_h_swiglu`、`a8w4_down_stream_h_bm32_sh_g128`，其中 `_sh` 表示共享专家已并入。
  - Decode（decode 档）只有一个 `a8w4_decode_fused_h_ar`，其中包含路由专家、共享专家和 all-reduce。
- **逻辑**：按本卡 token 数和完整权重计算的尺寸。共享专家并入路由 kernel 时，按排序块计算，并按本卡 `I` 切片读取权重，无法单独计时。
- **O-A 的“分组”**：这是模型结构上的分组（`o_groups` = 8，`o_lora_rank` = 1024），与量化分组无关。
  - **输入切分**：每个 token 的注意力输出共 64 头 × 512 = 32768 维，按头切成 8 组，每组 8 头 × 512 = 4096 维。
  - **独立投影**：每组使用自己的 W_a^g（1024 × 4096），把 4096 维压到 1024 维，组与组之间不混合。
  - **合并输出**：8 组输出拼成 8192 维，再由 O-B（wo_b，5120 × 8192）混合所有组。这相当于块对角的低秩分解：O-A 加 O-B 共 75.5M 参数，约为直接从 32768 投影到 5120 的 45%。
  - **权重存储**：checkpoint 中的 `wo_a.weight` [8192, 4096] 就是这 8 个 [1024, 4096] 矩阵按行堆叠，前向时用 `view(G, 1024, 4096)` 拆回各组。
  - **计算方式**：`einsum("tgd,grd->tgr")` 按组执行批量 GEMM，即 “G 组 × (M × 1024 × 4096)”。
  - **它不是沿 N 合并的普通 GEMM**：只有输出沿 N 拼接（8 × 1024 = 8192），每组的输入 A 是这个 token 不同的 4096 维切片，K 不共享。
    - 若改写成单个普通 GEMM，就是 [M, 32768] 乘以 32768 × 8192 的块对角权重。非对角块全为 0，FLOPs 和权重读取都会变为 8 倍。
    - 因此实现上采用 batched GEMM（batch = 8）：A 的 batch 步长为 4096，B 的 batch 步长为 1024 × 4096，输出按 token 连续写成 [M, 8192]。代码见 `_wo_a_bf16_bmm_token_major` 的 `torch.bmm(o.transpose(0, 1), wo_a.transpose(1, 2))`。
    - hipBLASLt 一次启动就能完成 8 组。Prefill 时有 608 个 WG，即 8 组 × 76 个 tile；它与一个 [4096, 8192, 4096] 普通 GEMM 的 FLOPs 和 tile 数相同，但每组读取的 A 不同。
    - **kernel 本身就是普通 GEMM kernel**：trace 中 O-A（608 WG）与 Prefill 的 Index Q（普通单个 GEMM，4096 × 4096 × 1280，304 WG）使用同一个 kernel 二进制，完整名称相同，`kernel_id` 都是 14114。
      - Tensile kernel 名中的 `Cijk` 表示 C[i, j, k]，其中 k 是 batch 下标，所以所有 hipBLASLt GEMM kernel 都是 strided batched GEMM，普通 GEMM 就是 batch = 1。
      - O-A 以 batch = 8 加上各 batch 的 A/B/C 步长启动，得到 8 × 76 = 608 个 WG；Index Q 以 batch = 1 启动，得到 16 × 19 = 304 个 WG。
      - “分组”只体现在启动参数中，kernel 代码本身没有区别。
  - **按阶段的组数**：Prefill 在 CP 下每卡持有全部 8 组；Decode 为 attention TP4，每卡 2 组（16 头），所以 O-B 的 K 只有 2048，之后需要 all-reduce。
- **O-A 原始权重的量化**：与其他 FP8 投影相同，权重为 FP8 E4M3FN [8192, 4096]，E8M0 scale 为 [256, 128]，即每个 32×32 块一个 2 的幂 scale。
  - 1024 正好是 32 的倍数，所以量化块不会跨组：每组对应 [32, 128] 个块 scale。
  - SGLang 只在块 scale 为 128×128 时启用 FP8 wo_a（`wo_a_fp8_gemm_enabled`）；其他块大小都会在加载时反量化为 BF16。
  - 这次反量化是无损的：FP8 值乘以 2 的幂后可以用 BF16 精确表示。代价是显存翻倍，每层每卡由约 32 MiB 增加到 64 MiB。
  - 因此本 trace 中，O-A 在三个阶段都是 BF16 权重 × BF16 激活的分组 GEMM，激活不量化。
  - gfx942 上另有逐通道重新量化的 FP8 路径（`SGLANG_GFX942_FP8_WO_A` 等），默认关闭，本 trace 未使用。

## 4. 每层时间（µs/层）

同一层多次调用先相加，再对多轮取均值，最后对该阶段中出现该投影的层取均值。“核心内核 ×WG”列中的 WG 是 workgroup 数，可用于反推 M。

### 4.1 Prefill 前段 L0–19（M = 4096）

| 投影 | 出现层 | M × N × K | 核心内核 ×WG | 核心 | 激活量化 | 反量化 | 合计 |
|---|---|---|---|---:|---:|---:|---:|
| Q-A + KV | 每层 | 4096 × 1792 × 5120 | `hipBLASLt MT128x96x128` ×602 | 145.05 | 23.24 | 19.80 | **188.10** |
| Q-B | 每层 | 4096 × 32768 × 1280 | `hipBLASLt MT192x256x64` ×2736 | 626.16 | 8.85 | 8.14 | **643.15** |
| O-A | 每层 | 8 组 × (4096 × 1024 × 4096) | `hipBLASLt MT256x224x64` ×608 | 431.25 | — | — | **431.25** |
| O-B | 每层 | 4096 × 5120 × 8192 | `hipBLASLt MT320x224x64` ×304 | 514.89 | 31.70 | 26.93 | **573.53** |
| **主注意力四项合计** | 每层 | | | **1717.36** | **63.79** | **54.87** | **1836.03** |
| Router | 每层 | 4096 × 384 × 5120 | `hipBLASLt MT64x96x128` ×258 | 42.31 | — | — | 42.31 |
| mHC（2 次） | 每层 | 2 × (4096 × 24 × 20480) | `hipBLASLt BSS MT64x48x256` ×258 | 108.82 | — | — | 108.82 |
| Engram WKV | L1、L14 | 4096 × 25600 × 6144 | `hipBLASLt MT256x192x64` ×2200 | 2176.73 | 32.30 | 20.63 | 2229.66 |
| 压缩器 KV + Gate | L2、L8、L14 | 16384 × 1024 × 5120 | `hipBLASLt BSS MT256x224x64` ×296 | 297.87 | — | — | 297.87 |
| 压缩器 KV | L20 ¹ | 16384 × 512 × 5120 | `hipBLASLt MT128x224x64` ×296 | 160.25 | — | — | 160.25 |
| Index K | L2、L8、L14、L20 ¹ | 16384 × 128 × 512 | `hipBLASLt MT64x128x128` ×256 | 12.32 | — | — | 12.32 |
| Index Q（2 次） | L2、L8、L14 | 2 × (4096 × 4096 × 1280) | `hipBLASLt MT256x224x64` ×304 | 162.25 | 15.36 | 14.03 | 191.65 |
| Index W（2 次） | L2、L8、L14 | 2 × (4096 × 32 × 5120) | `hipBLASLt MT16x32x256` ×256 | 32.29 | — | — | 32.29 |
| mHC 源端 | L20 ¹ | 4096 × 24 × 20480 | `hipBLASLt BSS MT64x48x256` ×258 | 53.94 | — | — | 53.94 |
| 共享专家 Gate+Up（副 stream） | 每层 | 4096 × 4608 × 5120 | `kernel_gemm_0` ×768 | 179.15 | 17.22 ² | — | 196.37 |
| 共享专家 Down（副 stream） | 每层 | 4096 × 5120 × 2304 | `kernel_gemm_0` ×1280 | 690.74 ³ | † | — | 690.74 + † |

¹ L20 的这些算子在切换到尾段之前按全长执行。
² `row_quant_fp8_0` 是 MegaMoE prefill 档的第一步，在主 stream 上逐行量化本卡的 `x`。路由入口 `a8w4_quant_ag_pq_head` 与侧流上的共享专家 Gate+Up 共用这份 FP8 数据。
³ 两个共享专家 GEMM 都是 MegaMoE 在侧流（stream 7）上发出的 preshuffle FP8 GEMM，与主 stream 并行。
  - Gate+Up 主要与 `a8w4_quant_ag_pq_head` 等量化或通信 kernel 重叠。
  - Down 按设计等待路由的行 tile 切分完成后才发出，因此全程与路由 down `a8w4_down_lm128_*` 重叠。
  - 表中是 kernel 自身时长，不是独占时间。
† `a8w4_shared_mid_swiglu`（SwiGLU + 逐行 FP8 量化）在其余 13 个层中的中位约 25.4 µs。
  - 在 L7、L12、L13、L15、L17、L18、L19，它被拉长到约 1.3 ms：常驻的路由 gate-up `a8w4_gateup_lm128_g128` 占满全部 CU，它要等 gate-up 结束才能执行。
  - 所有调用的最小值为 20.63 µs，中位 27.24 µs，均值 551.63 µs。

### 4.2 Prefill 尾段 L20–39（M = 32）

| 投影 | 出现层 | M × N × K | 核心内核 ×WG | 核心 | 激活量化 | split-K 归约 / 后处理 | 合计 |
|---|---|---|---|---:|---:|---:|---:|
| Q-A + KV | 每层 | 32 × 1792 × 5120 | `w8a8_block_fp8_matmul_hopper` ×448 | 11.83 | 4.32 | 4.30 | **20.45** |
| Q-B | 每层 | 32 × 32768 × 1280 | `w8a8_block_fp8_matmul` ×512 | 23.98 | 4.38 | — | **28.36** |
| O-A | 每层 | 8 组 × (32 × 1024 × 4096) | `hipBLASLt MT16x32x256` ×512 | 25.17 | — | — | **25.17** |
| O-B | 每层 | 32 × 5120 × 8192 | `w8a8_block_fp8_matmul_hopper` ×640 | 33.49 | 4.14 | 4.33 | **41.96** |
| **主注意力四项合计** | 每层 | | | **94.47** | **12.84** | **8.63** | **115.94** |
| Router | 每层 | 32 × 384 × 5120 | `router_gemv_split_k_kernel` ×240 | 4.86 | — | 5.04 | 9.90 |
| mHC（2 次，融合） | 每层 | 2 × (32 × 24 × 20480) | `hc_boundary_partial_kernel` ×160 | 19.73 | — | 12.78 | 32.52 |
| Index Q（2 次） | L20、24、28、32、36 | 2 × (32 × 4096 × 1280) | `w8a8_block_fp8_matmul` ×512 | 19.97 | 8.91 | — | 28.88 |
| Index W（2 次） | L20、24、28、32、36 | 2 × (32 × 32 × 5120) | `router_gemv_split_k_kernel` ×20<br>`hipBLASLt MT16x16x256` ×24 | 12.10 | — | — | 12.10 |
| LM Head | 层外 | 1 × ≈32320 × 5120 | `hipBLASLt MT384x16x64` ×255 | 100.14 | — | — | 100.14 |
| 共享专家 Gate+Up（与路由专家同核） | 每层 | 32 × 4608 × 5120（逻辑） | `a8w4_gateup_stream_sh_q_h_swiglu` ×3600 | 101.78 | ‡ | — | 101.78 + ‡ |
| 共享专家 Down（与路由专家同核） | 每层 | 32 × 5120 × 2304（逻辑） | `a8w4_down_stream_h_bm32_sh_g128` ×4000 | 116.24 | — | — | 116.24 |

‡ `a8w4_quant_ag_sort_det` 合并了量化、跨卡 all-gather 和排序。它运行时，本卡没有其他 kernel 并行；各层中位值从 L20 的约 346 µs 增至一千多 µs，主要时间花在等待其他卡。最小值 12.10 µs 可视为无等待时的成本上限；所有调用的中位为 1207.69 µs，均值为 1215.10 µs。

### 4.3 Decode L0–39（M = 8，已计入激活量化）

| 投影 | 出现层 | M × N × K | 核心内核 ×WG | 核心 | 激活量化 | split-K 归约 / 后处理 | 合计 |
|---|---|---|---|---:|---:|---:|---:|
| Q-A + KV | 每层 | 8 × 1792 × 5120 | `w8a8_block_fp8_matmul_hopper` ×448 | 7.79 | 4.96 | 4.87 | **17.62** |
| Q-B | 每层 | 8 × 8192 × 1280 | `w8a8_block_fp8_matmul` ×512 | 11.23 | 4.88 | — | **16.11** |
| O-A | 每层 | 2 组 × (8 × 1024 × 4096) | `hipBLASLt MT32x16x256` ×256 | 10.04 | — | — | **10.04** |
| O-B | 每层 | 8 × 5120 × 2048 | `w8a8_block_fp8_matmul_hopper` ×640 | 7.90 | 4.92 | 5.32 | **18.14** |
| **主注意力四项合计** | 每层 | | | **36.96** | **14.76** | **10.19** | **61.90** |
| Router | 每层 | 8 × 384 × 5120 | `router_gemv_split_k_kernel` ×240 | 5.02 | — | 4.94 | 9.96 |
| mHC（2 次，融合） | 每层 | 2 × (8 × 24 × 20480) | `hc_boundary_partial_kernel` ×160 | 15.53 | — | 13.29 | 28.82 |
| Engram WKV | L1、L14 | 8 × 25600 × 6144 | `w8a8_block_fp8_matmul` ×1600 | 74.78 | 5.12 | — | 79.90 |
| 压缩器 KV + Gate | L2、L8、L14 | 8 × 1024 × 5120 | `hipBLASLt BSS MT32x16x256` ×192 | 9.27 | — | — | 9.27 |
| 压缩器 KV | L20 | 8 × 512 × 5120 | `hipBLASLt MT16x16x256` ×192 | 8.43 | — | — | 8.43 |
| Index K | L2、L8、L14、L20 | 8 × 128 × 512 | `hipBLASLt MT16x16x256` ×8 | 5.76 | — | — | 5.76 |
| Index Q（2 次） | L2、8、14、20、24、28、32、36 | 2 × (8 × 4096 × 1280) | `w8a8_block_fp8_matmul_hopper` ×512 | 10.29 | 9.51 | 9.76 | 29.55 |
| Index W（2 次） | L2、8、14、20、24、28、32、36 | 2 × (8 × 32 × 5120) | `router_gemv_split_k_kernel` ×20 | 10.08 | — | 4.35 | 14.42 |
| LM Head | 层外 | 8 × ≈32320 × 5120 | `hipBLASLt MT384x16x64` ×255 | 93.37 | — | — | 93.37 |
| 共享 + 路由专家（含 all-reduce） | 每层 | 共享部分（逻辑）：<br>Gate+Up 8 × 4608 × 5120<br>Down 8 × 5120 × 2304 | `a8w4_decode_fused_h_ar` ×2432 | 66.72 | 融合 ⁴ | — | 66.72 |

⁴ MegaMoE 的入口只接受 BF16 `x`，所以没有单独的 MoE 激活量化 kernel。`x` 在 `a8w4_decode_fused_h_ar` 内逐行量化为 FP8，`mid` 也在同一 kernel 内按片逐行量化，量化时间包含在 66.72 µs 中，无法拆出。

## 5. 口径与依据

- **计时范围**：只统计 GPU kernel 时长，不等于端到端延迟。除表中标明与路由专家同核的行外，不含路由专家；也不含 NCCL 和自定义通信 kernel、普通 RMSNorm、注意力 kernel 及采样。副 stream 的 kernel 与主 stream 并行，不能直接相加。
- **尺寸来源**：所有尺寸均按 M × N × K 书写，N × K 来自 checkpoint 权重形状。GPU trace 不记录张量形状，M 和分片由 hipBLASLt tile × WG 数、Triton grid 以及量化 kernel 的 grid 反推。例如：
  - Prefill Q-A+KV：⌈1792/128⌉ × ⌈4096/96⌉ = 14 × 43 = 602 WG。
  - split-K 归约 grid = M × N / 256：尾段为 32 × 1792 / 256 = 224，Decode 为 8 × 1792 / 256 = 56。
  - LM Head：尾段 M = 1，因为 prefill 只计算末 token，其后的 logits kernel 只覆盖一行 vocab，`greedy_sample` 只有 1 个 WG。Decode 中 M = 8，其后 `softcap_inplace_logits` 的 1010 个 WG 正好覆盖 8 × 129280 个 logits。
- **并行方式**：Decode 每卡 16 头，因此 Q-B 的 N、O-A 的组数和 O-B 的 K 都缩为 Prefill 的 1/4。LM Head 的 N 按 vocab 129280 四路切分推算。
- **BF16 路径条件**：`fp8_utils.py` 要求同时满足 32×32 分块、UE8M0、BF16 输出、存在 BF16 权重副本、输入未预量化、非 batch-invariant 且 M ≥ 64，才把 FP8 GEMM 换成 BF16 GEMM。
- **未计入或未推断的项**：
  - Index Q/W 每层调用 2 次是实测结果，未推断原因。
  - 层外 `_mhc_combine` 只做 4 路 hc 加权合并（尾段 4.50 µs、Decode 4.77 µs），checkpoint 中没有对应权重，不属于 GEMM，因此未计入。
  - 附件 `file_file.csv` 中 gfx942 只有 6 组 N,K，均不对应本模型的投影，未使用。
- **参考来源**：
  - [评测指南](https://github.com/bozha1115/sglang/blob/dsv41-flash-gfx942/evaluation/dsv4.1-flash-evaluation-guide.md)
  - [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)
  - [权重 index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/model.safetensors.index.json)
  - [deepseek_v4.py](https://github.com/bozha1115/sglang/blob/dsv41-flash-gfx942/python/sglang/srt/models/deepseek_v4.py)
  - [fp8_utils.py](https://github.com/bozha1115/sglang/blob/dsv41-flash-gfx942/python/sglang/srt/layers/quantization/fp8_utils.py)
  - [fp8.py](https://github.com/bozha1115/sglang/blob/dsv41-flash-gfx942/python/sglang/srt/layers/quantization/fp8.py)（e4m3fnuz 规范化与 BF16 权重缓存）
  - [mhc_boundary_hip.py](https://github.com/bozha1115/sglang/blob/dsv41-flash-gfx942/python/sglang/kernels/ops/layernorm/mhc_boundary_hip.py)
  - [MegaMoE gfx942 kernel 设计（kernels.md）](https://github.com/luocheng25/aiter/blob/luocheng/mega-tp-w2h-v3/aiter/ops/flydsl/kernels/mega_moe_tp_gfx942/kernels.md)：第 1.1 节说明分档，第 2.1 节说明共享专家的 FP8 格式，第 2.2 节说明量化，第 3.6 节说明共享专家。
  - [mega_moe_tp_gfx942.py](https://github.com/luocheng25/aiter/blob/luocheng/mega-tp-w2h-v3/aiter/ops/flydsl/mega_moe_tp_gfx942.py)：包含 BF16 入口和 `SHARED_GEMM` tile 表。
