# DeepSeek-V4.1-Flash dense FP8 GEMM 在 gfx942 上：总结

日期：2026-12-19。测试硬件：MI300X（gfx942，304 CU，750 W）。trace 来自 MI325X。

本文总结整个工作，分三部分：

1. 精度：blockwise 与 PTPC、原生 MXFP8 的比较，参考是 BF16。
2. 性能：
   - MI300X 上替换前后的实测；
   - 按相同比率推算到 MI325X；
   - MI325X 端到端收益的估计。
3. 集成：sglang 的改动和 aiter 的主要接口。

细节见 [README.md](README.md) 中列出的各文档。

## 0. 结论

- **精度**：blockwise 指权重 128×128、激活 1×128 FP32 scale。
  - 7 类 dense GEMM 的误差都不高于原生 MXFP8：2.25–2.56e-2，原生为 2.65–2.68e-2。
  - 有离群通道时，blockwise 只有原生的 0.4–0.65 倍。
  - PTPC 在普通输入上与原生相当；在重尾输入（w2）上比 blockwise 差，2.59e-2 对 2.25e-2。
  - A16W8（M ≤ 64）不量化激活，只剩权重转换误差（≤ 1e-6）和 BF16 输出舍入（约 1.6e-3）。
  - GSM8K 各方案之间没有显著差别。
- **性能（MI300X 实测）**：trace 中可替换的 5 个投影共 14 行，按 kernel 复测；旧路径先在本机调优。
  - prefill 前段 **1.48x**，尾段 **1.86x**；
  - decode **2.55x**。
- **MI325X 推算**：按每行相同的加速比，
  - prefill 每次 forward 的这部分 GEMM 从 35.09 ms 降到 23.41 ms，节省 11.68 ms；
  - decode 每 step 从 2.47 ms 降到 0.96 ms，节省 1.51 ms。
- **MI325X 端到端估计**：
  - prefill 每次 forward 约 **1.05x**；
  - decode 每 step 约 **1.13x**（TPOT 13.04 → 11.53 ms）；
  - 8 条 32K 输入、各生成 1024 token：约 **1.11x**，保守估计 1.08x。
- **集成**：sglang 在加载时把 UE8M0 32×32 权重转成 128×128 FNUZ。forward 只调用 aiter 的 `gemm_a16w8_blockscale_bpreshuffle`，kernel 由 aiter 按 M 和调优表选择。

## 1. 精度

### 1.1 比较的方案

| 方案 | 激活 | 权重 | 用在 |
|---|---|---|---|
| 参考（BF16） | BF16，不量化 | 32×32 UE8M0 的精确反量化值 | 参考，按 FP64 计算 |
| 原生 MXFP8 | 1×32，UE8M0 scale，E4M3FN | 32×32 UE8M0，原样 | DeepSeek 原生格式（见注） |
| **blockwise**（采用） | 1×128，FP32 scale（amax / 240），E4M3FNUZ | 128×128 FNUZ，2 的幂 scale（转换方案 S1） | aiter A8W8，M > 64 |
| **A16W8**（采用） | BF16，不量化 | 同 blockwise | aiter A16W8，M ≤ 64 |
| PTPC | 每 token 一个 FP32 scale，E4M3FNUZ | 每个输出通道一个 2 的幂 scale（转换方案 S3） | 只用于对比 |

注：trace 分支的旧路径（Triton，以及反量化后接 BF16 GEMM）也按 1×32、2 的幂 scale 量化激活，数值上与原生 MXFP8 基本相同。

### 1.2 权重转换本身的误差

数据来自 [mxfp8_gfx942_accuracy.md](mxfp8_gfx942_accuracy.md) 2.3 节：权重的相对 Frobenius 误差 ‖W′ − W‖ / ‖W‖，W 为精确值，每类 GEMM 取 9 层中的最大值。

| 转换 | 权重误差 |
|---|---|
| **S1**：折叠成 128×128 块，块 scale 取 2 的幂（采用） | ≤ 3.9e-6 |
| S5：折叠成 32×128 块 | ≤ 1.7e-6 |
| S3：每个输出通道一个 2 的幂 scale（PTPC 用） | ≤ 4.7e-6 |
| S2：按 FP32 amax 重新量化 | 2.5–2.7e-2，不可用 |

- 激活不量化时，S1 让 GEMM 输出多出 ≤ 3.9e-6，S3 ≤ 4.8e-6（精度文档第 4 节）。
- S1、S5、S3 都只做 2 的幂缩放，基本无损；S2 要把每个尾数重新舍入，相当于多一次 FP8 量化。
- 所以误差主要来自激活量化。

### 1.3 GEMM 级误差（真实权重）

测法：

- 权重取 `/dev/shm/DeepSeek-V4.1-Flash` 中第 1、2、14、30 层的真实权重；Index Q 用第 2、14 层，Engram 用第 1、14 层。
- 激活是 M = 512 的代理数据：
  - 带 norm 的投影：RMS 归一化的高斯行，乘以 checkpoint 里该 GEMM 前面的 norm 权重；
  - w2：SiLU(g)·u，截断到 10；
  - wo_b 和 engram：高斯。
- “离群”指把 4 个输入通道放大 100 倍。
- 用 FP64 模拟，结果与“BF16 激活 × 精确权重”比较，取相对 L2 误差。表中是各层的最大值。
- 脚本：[scripts/accuracy_schemes.py](scripts/accuracy_schemes.py)。数据：[data/accuracy_schemes.json](data/accuracy_schemes.json)。

普通激活：

| GEMM | N × K | 原生 MXFP8 | **blockwise** | **A16W8** | PTPC |
|---|---|---:|---:|---:|---:|
| Q-A+KV（wq_a ‖ wkv） | 1792 × 5120 | 2.67e-2 | **2.56e-2** | 9.5e-8 | 2.65e-2 |
| Q-B（wq_b） | 32768 × 1280 | 2.66e-2 | **2.56e-2** | 1.7e-7 | 2.65e-2 |
| O-B（wo_b） | 5120 × 8192 | 2.67e-2 | **2.56e-2** | 1.0e-7 | 2.65e-2 |
| Index Q（indexer.wq_b） | 4096 × 1280 | 2.65e-2 | **2.55e-2** | 4.1e-7 | 2.65e-2 |
| Engram WKV | 25600 × 6144 | 2.67e-2 | **2.55e-2** | 9.3e-7 | 2.66e-2 |
| 共享专家 w1 ‖ w3 | 4608 × 5120 | 2.67e-2 | **2.55e-2** | 5.0e-7 | 2.65e-2 |
| 共享专家 w2 | 5120 × 2304 | 2.68e-2 | **2.25e-2** | 6.0e-7 | 2.59e-2 |

有离群通道：

| GEMM | 原生 MXFP8 | **blockwise** | **A16W8** | PTPC |
|---|---:|---:|---:|---:|
| Q-A+KV | 2.75e-2 | **1.73e-2** | 3.3e-8 | 1.74e-2 |
| Q-B | 2.70e-2 | **1.68e-2** | 2.7e-7 | 1.69e-2 |
| O-B | 2.72e-2 | **1.78e-2** | 2.0e-7 | 1.81e-2 |
| Index Q | 2.70e-2 | **1.60e-2** | 2.0e-7 | 1.61e-2 |
| Engram WKV | 2.64e-2 | **1.71e-2** | 7.9e-7 | 1.72e-2 |
| 共享专家 w1 ‖ w3 | 2.71e-2 | **1.76e-2** | 2.1e-7 | 1.78e-2 |
| 共享专家 w2 | 2.66e-2 | **1.08e-2** | 6.8e-7 | 1.13e-2 |

分析：

- **误差几乎全部来自激活量化**（2.2–2.7e-2），权重转换（≤ 1e-6）可以忽略。
- **blockwise 优于原生 MXFP8**：
  - FP32 scale 让每组的最大值正好映射到 240，被精确表示；
  - 2 的幂 scale（UE8M0）只移动指数，组的最大值仍要舍入。组大小 32 还是 128，对精度影响不大，见精度文档第 3 节。
  - 输入越偏重尾，GEMM 结果越由大元素决定，差距越大：w2 为 2.25e-2 对 2.68e-2；离群时为 1.1–1.8e-2 对 2.6–2.75e-2。
- **PTPC 介于两者之间**：
  - 它也用 FP32 scale，但一整行只有一个元素被精确表示。所以普通输入时与原生相当（2.65e-2），w2 比 blockwise 差（2.59e-2 对 2.25e-2）。
  - 离群通道正好是行最大值，所以离群时与 blockwise 接近。
- **A16W8 最准**：误差只有权重转换的部分。实测 kernel 还有 BF16 输出舍入，总误差约 1.7e-3（[04](04_trace_rows_kernel_level_mi300x.md)）。
- 对 BF16 输出的 kernel，所有方案都还要加上 BF16 输出舍入（约 1.6e-3）。它比 FP8 激活量化的误差小一个数量级。

### 1.4 端到端：GSM8K

测试条件：V4.1-Flash 全模型，TP4 + EP4，1319 题。数据来自精度文档 7.2 节和 [03](03_unified_a16w8_entry_and_rerank.md)。

| 路径 | 次数 | 平均 |
|---|---:|---:|
| blockwise（S1，所有 M 都走 A8W8） | 8 | **86.43%** |
| 之前的 MXFP8（Triton 32×32，激活按 1×32 量化） | 8 | 86.37% |
| BF16 展开（激活不量化） | 7 | 86.31% |
| 统一入口（M ≤ 64 走 A16W8，其余走 A8W8） | 1 | 86.2%（历史范围 84.8–87.3%） |

- S1 比 Triton 高 0.06 个百分点，95% 置信区间 [−0.62, +0.74]，差别不显著。
- 激活不量化的 BF16 展开也看不出差别。说明在 GSM8K 上，dense FP8 GEMM 不是精度瓶颈。
- PTPC 没有跑端到端。

### 1.5 为什么选 blockwise

1. **精度**：GEMM 级不差于原生 MXFP8 和 PTPC；重尾和离群输入时更好；端到端没有差别。
2. **权重转换无损**：只做 2 的幂折叠（≤ 3.9e-6），FP8 权重的大小不变，加载时一次完成。
3. **适合 gfx942**：
   - gfx942 没有 block-scaled MFMA，FP8 只有 FNUZ。
   - 128×128 blockscale 是 aiter 现有的格式：CK、CKTile、ASM、OPUS、FlyDSL 的 kernel 可以直接调优选用。
   - 小 M 时，同一份权重还能给 A16W8 用，连激活量化也省掉。

## 2. 性能

### 2.1 MI300X kernel 级：替换前后

完整测法见 [04_trace_rows_kernel_level_mi300x.md](04_trace_rows_kernel_level_mi300x.md)。

- 测的是 trace 第 2 节中可替换的 5 个投影，3 个阶段共 14 行。
- 每个 kernel 单独放进一个 CUDA graph 测；每次调用读冷权重；7 轮交替，取中位数。
- 旧路径：
  - M ≥ 64：1×32 量化 → 反量化 → hipBLASLt BF16 GEMM；
  - M < 64：1×32 量化 → Triton [32, 32] GEMM。
  - Triton 和 hipBLASLt 都先在本机调优。
- 新路径：
  - M > 64：1×128 量化 → A8W8，本测试中都是 FlyDSL pf1；
  - M ≤ 64：FlyDSL A16W8。

每次调用的时间（µs）：

| 阶段 | 投影 | 旧（本机调优后） | 新 | 加速 |
|---|---|---:|---:|---:|
| prefill 前段，M = 4096 | Q-A+KV | 182.77 | 107.47 | 1.70x |
| | Q-B | 622.21 | 398.64 | 1.56x |
| | O-B | 591.81 | 456.21 | 1.30x |
| | Index Q | 92.07 | 59.47 | 1.55x |
| | Engram WKV | 2128.02 | 1293.08 | 1.65x |
| prefill 尾段，M = 32 | Q-A+KV | 14.13 | 6.13 | 2.31x |
| | Q-B | 26.26 | 18.38 | 1.43x |
| | O-B | 36.93 | 18.30 | 2.02x |
| | Index Q | 12.07 | 3.92 | 3.08x |
| decode，M = 8 | Q-A+KV | 11.64 | 4.75 | 2.45x |
| | Q-B | 11.54 | 4.36 | 2.65x |
| | O-B | 12.08 | 4.50 | 2.68x |
| | Index Q | 9.69 | 3.18 | 3.05x |
| | Engram WKV | 81.47 | 42.02 | 1.94x |

各阶段乘以调用次数后的合计（µs）：

| 阶段 | 计量单位 | MI325X trace | MI300X 旧（调优前） | MI300X 旧（调优后） | MI300X 新 | 加速 |
|---|---|---:|---:|---:|---:|---:|
| prefill 前段 L0–19 | 每次 forward | 33129.5 | 34591.8 | 32744.3 | 22189.3 | **1.48x** |
| prefill 尾段 L20–39 | 每次 forward | 1959.8 | 1790.0 | 1666.9 | 895.2 | **1.86x** |
| decode | 每个 step | 2470.9 | 1876.6 | 1728.3 | 679.1 | **2.55x** |

### 2.2 推算到 MI325X

假设每行在 MI325X 上的加速比与 MI300X 相同。对每一行：

- MI325X 新时间 = trace 中的时间 ÷ MI300X 加速比；
- 节省 = 次数 × (trace 时间 − 新时间)。

| 阶段 | 投影 | 次数 | trace（µs） | 加速比 | 推算新时间（µs） | 节省（µs） |
|---|---|---:|---:|---:|---:|---:|
| prefill 前段 | Q-A+KV | 20 | 188.09 | 1.70x | 110.59 | 1550.0 |
| | Q-B | 20 | 643.15 | 1.56x | 412.06 | 4621.8 |
| | O-B | 20 | 573.52 | 1.30x | 442.11 | 2628.3 |
| | Index Q | 6 | 95.83 | 1.55x | 61.90 | 203.6 |
| | Engram WKV | 2 | 2229.66 | 1.65x | 1354.84 | 1749.6 |
| prefill 尾段 | Q-A+KV | 20 | 20.45 | 2.31x | 8.87 | 231.7 |
| | Q-B | 20 | 28.36 | 1.43x | 19.85 | 170.2 |
| | O-B | 20 | 41.96 | 2.02x | 20.79 | 423.4 |
| | Index Q | 10 | 14.44 | 3.08x | 4.69 | 97.5 |
| decode | Q-A+KV | 40 | 17.62 | 2.45x | 7.18 | 417.4 |
| | Q-B | 40 | 16.11 | 2.65x | 6.08 | 401.0 |
| | O-B | 40 | 18.14 | 2.68x | 6.76 | 455.3 |
| | Index Q | 16 | 14.77 | 3.05x | 4.84 | 158.8 |
| | Engram WKV | 2 | 79.90 | 1.94x | 41.21 | 77.4 |

| 阶段 | 计量单位 | trace 合计（µs） | 推算新合计（µs） | 节省 |
|---|---|---:|---:|---:|
| prefill 前段 | 每次 forward | 33129.5 | 22376.2 | 10.75 ms |
| prefill 尾段 | 每次 forward | 1959.8 | 1037.1 | 0.92 ms |
| decode | 每个 step | 2470.9 | 961.0 | 1.51 ms |

### 2.3 MI325X 端到端估计

用 [scripts/trace_spans.py](scripts/trace_spans.py) 从 trace 里量出每次 forward / 每个 step 的时间：

- 一次 forward / 一个 step 从主流上的 `_vocab_parallel_embedding_kernel` 开始，到 `greedy_sample_kernel` 结束；
- “忙”是所有 GPU 流上 kernel 时间段的并集；
- “相邻起点间隔”包括 CPU 与调度的间隙。

| | trace 中的次数 | 时长 | 忙 | 相邻起点间隔 |
|---|---:|---:|---:|---:|
| prefill forward（16384 token，CP4） | 7 | 241.3 ms（236.5–247.3） | 227.2 ms | 249.9 ms |
| decode step（batch 8） | 31 | 12.55 ms（中位 12.70） | 12.04 ms | 13.04 ms |

这 5 个投影占 prefill forward 时长的 14.5%，占 decode step 时长的 19.7%。

从每次 forward / 每个 step 中减去 2.2 节的节省。保守估计改为减去 MI300X 上实测的绝对节省：prefill 11.33 ms，decode 1.05 ms。

| | 旧（trace） | 新（推算） | 加速 | 保守估计 |
|---|---:|---:|---:|---:|
| prefill，每次 forward（按相邻起点间隔） | 249.9 ms | 238.2 ms | **1.049x** | 1.047x |
| prefill，每次 forward（按时长） | 241.3 ms | 229.6 ms | 1.051x | 1.049x |
| decode，每个 step（按相邻起点间隔，即 TPOT） | 13.04 ms | 11.53 ms | **1.131x** | 1.087x |
| decode，每个 step（按时长） | 12.55 ms | 11.04 ms | 1.137x | 1.091x |

例子：8 条请求，每条输入 32K token（共 16 次 prefill forward），之后在 batch 8 下 decode。

| 每条输出长度 | 旧 | 新 | 加速 | 保守估计 |
|---:|---:|---:|---:|---:|
| 256 | 7.34 s | 6.76 s | 1.085x | 1.065x |
| 1024 | 17.36 s | 15.62 s | **1.111x** | 1.078x |
| 4096 | 57.43 s | 51.05 s | 1.125x | 1.085x |

估计的前提与局限：

- **加速比相同的假设**：
  - MI325X 与 MI300X 同为 gfx942、304 CU。
  - MI325X 的显存带宽更高（6.0 对 5.3 TB/s），功耗上限也更高（1000 对 750 W）。
  - decode 和 prefill 尾段受带宽限制，prefill 前段在 MI300X 上受功耗墙限制。所以 MI325X 上的实际比率可能有出入，需要在 MI325X 上实测确认。
- **trace 的 decode 时间偏大**：trace 是在 CUDA graph 加 profiler 下采的，每个 kernel 的时间偏大。同一组 GEMM，trace 合计 2470.9 µs，本机调优后实测 1728.3 µs。所以保守估计改用 MI300X 实测的绝对节省。
- **旧路径用的激活量化不同**：本机的旧路径用 aiter 的 `per_group_quant_hip` 做 1×32 量化，比 trace 分支的量化快。所以 MI300X 上测得的旧路径时间可能偏低，加速比偏保守。
- **不包括的部分**，这两部分保持不变：
  - O-A（wo_a 分组 GEMM，aiter 没有对应 kernel）：prefill 每次 forward 20 × 431 µs，decode 每 step 40 × 10 µs；
  - 共享专家：在 MegaMoE 里计算，不走 dense GEMM。
- **MI300X 上已实测的端到端**（基线和并行方式都与上面不同，仅作参考）：
  - TP4，32 条 × 16K prefill：blockwise 30.2k tok/s，调优后的 Triton 26.9k（+12%），BF16 展开 29.7k（+1.7%）。见设计文档 9.5 节。
  - 统一入口与之前的 sglang 集成相比：prefill 512 / 2048 token 的吞吐 +8.5% / +22%，decode TPOT 持平。见 [03](03_unified_a16w8_entry_and_rerank.md)。

## 3. 集成

### 3.1 sglang

分支 `gfx942-mxfp8-block128`，基于 upstream `f78d9ce123`。改动的文件：

| 文件 | 内容 |
|---|---|
| `python/sglang/srt/layers/quantization/mxfp8_block128_gfx942.py`（新） | 判断、转换和 linear |
| `python/sglang/srt/layers/quantization/fp8.py` | 在 `Fp8LinearMethod` 中加 3 处调用 |
| `python/sglang/srt/environ.py` | 开关 `SGLANG_GFX942_MXFP8_BLOCK128`，默认开 |
| `python/sglang/kernels/ops/quantization/fp8_kernel.py`、`python/sglang/kernels/ops/gemm/fp8_kernel.py`，以及 10 个 MI300X `block_shape=[32, 32]` 配置 | 回退路径（Triton [32, 32]）：调优配置、HIP 上的 split-K、分块的 1×32 量化 |
| `test/registered/unit/layers/quantization/test_mxfp8_block128_gfx942.py` | 单元测试，7 个 |

调用流程：

```
Fp8LinearMethod.__init__
  block128_from_block32 = use_block128_for_ue8m0_block32(weight_block_size, scale_fmt)
    条件：weight_block_size == [32, 32]、scale_fmt == "ue8m0"；
          ROCm gfx942（不含 gfx95x）；SGLANG_GFX942_MXFP8_BLOCK128 打开；
          没有指定 --fp8-gemm-backend triton；aiter 有统一入口

Fp8LinearMethod.process_weights_after_loading(layer)        # 加载时一次
  convert_layer_to_block128_fnuz(layer)                     # N % 16 != 0 时返回 False，保留原路径
    convert_ue8m0_block32_to_block128_fnuz(weight, weight_scale_inv)
      E4M3FN [N, K] + UE8M0 [N/32, K/32]
        -> E4M3FNUZ [N, Kp] + FP32 [N/128, Kp/128]
      byte = RNE_fnuz(x * 2^(c - E) / 2)，块 scale = 2^(E - 126)
      （Kp 为 K 向上取整到 128）
    shuffle_weight(qweight, (16, 16))
    layer.block128_fnuz = True

Fp8LinearMethod.apply(layer, x, bias)                       # 每次 forward
  block128_fnuz_linear(layer, x, bias)
    aiter.gemm_a16w8_blockscale_bpreshuffle(x2d, layer.weight, layer.weight_scale_inv, out_dtype)
```

- sglang 中不再有 M 阈值，kernel 全部由 aiter 选。
- 回退：`SGLANG_GFX942_MXFP8_BLOCK128=0` 或 `--fp8-gemm-backend triton` 时，走原来的 Triton [32, 32] 路径，它在 `8484ab5228` 中已按 MI300X 调优。
- 不支持预量化的激活输入（`(fp8, scale)` 二元组），会报错。
- 转换后的权重不支持在线更新。

commit（均为本地，未 push）：

| commit | 内容 |
|---|---|
| `d174565bb2` | gfx942 上把 UE8M0 32×32 FP8 linear 转成 128×128 block FP8 |
| `b21c2bfdd0` | decode 大小的 M 走 FlyDSL A16W8 |
| `976b6a40e8` | linear 只调用 aiter 的统一入口 |
| `8484ab5228` | Triton [32, 32] 回退路径：MI300X 调优配置、split-K、分块 1×32 量化 |

### 3.2 aiter

分支 `gfx942-a16w8-blockscale-small-m`，基于 PR #8765 的 `d65d54b75`。

主要接口：

| 接口 | 位置 | 说明 |
|---|---|---|
| `aiter.gemm_a16w8_blockscale_bpreshuffle(X, WQ, w_scale, dtype=bf16)` | `aiter/ops/gemm_op_a16w8.py` | **统一入口**，见下文 |
| `run_gemm_a16w8_blockscale(X, WQ, w_scale, Out=None, config=None)`<br>`usable_config(M, N, K, KP, device_index)`<br>`select_config(M, N, K, KP, cu_num)` | `aiter/ops/flydsl/gemm_a16w8_blockscale.py` | FlyDSL A16W8，kernel 在 `aiter/ops/flydsl/kernels/gemm_a16w8_blockscale_gfx942.py`。配置为 (N_TILE, M_TILE, KW, D, SK, NG)，SK 是 split-K，NG 是 N tile 上的 wave 分组 |
| `aiter.gemm_a8w8_blockscale_bpreshuffle(XQ, WQ, x_scale, w_scale, dtype)` | `aiter/ops/gemm_op_a8w8.py` | A8W8 blockscale，按调优表在 CK / CKTile / ASM / OPUS / FlyDSL 中选 kernel |
| FlyDSL A8W8 pf1 kernel | `aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave_gfx942.py` | PR #8765 的 kernel，本分支加了：<br>• LDS 中转的 epilogue<br>• 整数运算的 BF16 舍入<br>• 128×256、256×128 tile |
| `aiter.per_group_quant_hip(x, quant_dtype=fp8, group_size=128, transpose_scale=True)` | `aiter/ops/quant.py` | 1×128、FP32 scale 的 FNUZ 激活量化 |
| `aiter.ops.shuffle.shuffle_weight(w, (16, 16))` | `aiter/ops/shuffle.py` | 权重预排布 |

统一入口的参数：

- `WQ`：`shuffle_weight(.., (16, 16))` 后的 E4M3FNUZ，形状 [N, KP]。KP 是 K 向上取整到 128，补的列为 0。
- `w_scale`：FP32 [ceil(N/128), KP/128]。

选择逻辑：

```
M == 0                                              -> 空输出
M <= AITER_A16W8_BLOCKSCALE_MAX_M（默认 64），
  X 和输出都是 BF16，且 usable_config 有可用配置     -> FlyDSL A16W8，激活不量化
否则                                                 -> K 补齐到 KP
                                                       -> per_group_quant_hip 1×128
                                                       -> gemm_a8w8_blockscale_bpreshuffle
```

配置与调优：

| 文件 / 工具 | 说明 |
|---|---|
| `aiter/configs/a16w8_blockscale_tuned_gemm.csv` | A16W8 的 60 行。可用环境变量 `AITER_CONFIG_GEMM_A16W8_BLOCKSCALE` 替换 |
| `aiter/configs/model_configs/dsv41flash_a8w8_blockscale_bpreshuffle_tuned_gemm.csv` | A8W8 的 144 行，覆盖 TP4 的 7 个形状和 CP4 的 2 个形状，默认与 aiter 自带的表合并加载 |
| `csrc/gemm_a16w8_blockscale/gemm_a16w8_blockscale_tune.py -i … -o … --mp 8 --shape_grouped` | A16W8 tuner |
| `csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py --preshuffle --libtype all --splitK --mp 8 --shape_grouped --rerank` | A8W8 tuner。`--rerank` 按实际用法重新计时：量化后接 GEMM、冷权重、CUDA graph |
| 环境变量 `AITER_A16W8_BLOCKSCALE_MAX_M` | 默认 64；设为 0 关闭 A16W8 |
| `op_tests/test_flydsl_gemm_a16w8_blockscale_gfx942.py` | A16W8 的测试 |

commit（均为本地，未 push）：

| commit | 内容 |
|---|---|
| `895d0d7f3`、`85a479be9`、`1d04410f2` | FlyDSL A8W8 pf1：LDS epilogue、整数舍入、新 tile |
| `6f689c2d0`、`0f16aec8b`、`7b0d37559` | FlyDSL A16W8 小 M kernel |
| `1e2214136` | A16W8 调优表与 tuner |
| `5bb80b6a0` | A8W8 tuner 的 `--rerank` |
| `b7f972e44` | 统一入口与 TP4 调优行 |
| `70302984a` | CP4 prefill 的调优行 |
| `4c7689ab7` | gfx942 FP4 MQA-logits indexer kernel（来自 PR #7017），缓存编译后的 launch。DeepSeek-V4 的 indexer 在 gfx942 上需要它，与 GEMM 无关 |
| `5463fe456`、`6fac97181` | 本目录的文档、脚本和数据 |
