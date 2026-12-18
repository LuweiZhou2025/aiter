# DeepSeek-V4.1-Flash FP8（UE8M0 32×32）/ MXFP8 权重在 gfx942 上的 GEMM：转换方案、精度与 prefill kernel

日期：2026-12-14（第 9 节 sglang 集成、GSM8K、Triton 调优与 TP4 / TP8 性能：2026-12-15；5.6 节 ATT 分析、epilogue 与更小的 tile：2026-12-16）。硬件：MI300X（gfx942，304 CU，750 W）。代码：

- 转换 + 激活量化 + GEMM 入口：pyhip `src/contrib/flydsl/gemm_mxfp8_gfx942.py`
- GEMM kernel（aiter PR #8765 的 FlyDSL 2x4-LDS pf1 kernel，本次加了 early barrier / RNE / 计时选项、经 LDS 合并写的 epilogue、256×128 与 128×256 tile）：pyhip `src/contrib/flydsl/gemm_a8w8_blockscale_gfx942_2x4_lds_pf1.py`
- 测试：pyhip `tests/contrib/gemm/test_mxfp8_gfx942.py`
- 精度研究与性能脚本：pyhip `tests/contrib/gemm/mxfp8_gfx942/`；其中 ATT 与 sglang 相关的脚本已复制到 [scripts/att/](scripts/att/) 和 [scripts/sglang/](scripts/sglang/)
- sglang 集成（第 9 节）：启动与评测脚本 [scripts/sglang/](scripts/sglang/)

> 本文原来放在 pyhip 仓库的 docs 下，文中的 pyhip 路径都相对 pyhip 仓库根目录。文中提到的补丁（`sglang/*.patch`）、原始数据（`*.json`、`*.txt`、`*.csv.gz`）以及 `pr8765/`、`tile_bench.py` 等脚本没有保留下来，只保留了文件名。

## 0. 结论速览

| 问题 | 结论 |
|---|---|
| V4.1-Flash 的 FP8 权重是什么格式 | E4M3FN 元素 `[N, K]` + UE8M0 scale `[N/32, K/32]`，即 32×32 块（`weight_block_size [32, 32]`，`scale_fmt ue8m0`），激活 dynamic。沿 K 每 32 个一个 2 的幂 scale，和 OCP MXFP8（1×32）同一类。 |
| gfx942 能否直接算 | 不能。MFMA 只接受 E4M3FNUZ，没有带 block scale 的 MFMA。 |
| 采用的转换 | **离线**把每个 32×32 块的 UE8M0 scale 相对所在 128×128 块的最大指数，以 2 的幂折进 FP8 字节（RNE 到 FNUZ），每个 128×128 块留一个 2 的幂 FP32 scale。之后就是标准 a8w8 128×128 blockscale 格式，直接用 PR #8765 的 kernel。 |
| 精度损失 | 9 层 × 8 类真实 GEMM 权重：权重相对误差 ≤ 3.9e-6，GEMM 输出增加的误差 ≤ 3.9e-6，比 FP8 激活量化本身的误差（约 2.5e-2）小 4 个数量级。 |
| 128 blockwise 和"类 MXFP4"哪个更准 | 都用 2 的幂折叠时，128×128 块总体比 per-channel（类 fd2）更准：per-channel 的误差在 7 类 GEMM 上是它的 1.2–3.4 倍，wq_b 上两者相当（两者都可忽略）。32×128 块最准（约为 128×128 的一半），但要改 kernel。**FP32 amax 重新量化（非 2 的幂 scale）不可用**：权重误差 2.5e-2，GEMM 误差 +40%。 |
| 激活怎么转 | BF16 直接动态量化成 1×128、FP32 scale（amax/240）的 E4M3FNUZ。实测精度不低于 V4.1 原生的 1×32 UE8M0 MXFP8 激活（GEMM 输出相对 L2 误差：普通输入 2.27–2.56e-2 vs 2.54–2.67e-2；有离群通道时 1.3e-2 vs 2.7e-2）。 |
| kernel 效率 | 在 pf1 上把 compute 结束的 barrier 提前到最后一条只读寄存器的 MFMA 之前（`early_barrier=1`），理想形状 hot-loop MFMA 效率 94.4% → **95.8%**（preshuffled B），plain B 92.8% → 94.3%。 |
| 吞吐 | FP8 满载时 MI300X 顶在 750 W 功耗墙，SCLK 被压到约 0.9–1.1 GHz，墙钟吞吐约 1.05–1.12 PFLOPS；hot-loop 效率提升基本被降频抵消（持续运行 1086.6 vs 1087.9 TFLOPS）。 |
| sglang 集成 | upstream sglang 新增 `mxfp8_block128_gfx942.py`：gfx942 上遇到 `[32, 32]` + ue8m0 的 FP8 linear，加载时做 S1 转换；M ≥ 8192 且 K ≥ 512 用 PR #8765 的 FlyDSL kernel，其余用 aiter CK bpreshuffle（同一份权重，输出逐位相同）。见第 9 节。 |
| GSM8K（V4.1-Flash 全模型，TP4 + EP4） | S1 86.43%（8 次平均），之前的 MXFP8（Triton 32×32）86.37%（8 次），BF16 展开 86.31%（7 次）。S1 − Triton = +0.06 点，95% 置信区间 [−0.62, +0.74]，没有可测的精度差别。 |
| 端到端 prefill（16K） | 32 条 × 16384 token，chunked prefill 16384。TP4：S1 30.2k，BF16 展开 29.7k，调优后的 Triton 26.9k tok/s。TP8：34.5k、33.8k、31.1k tok/s（9.5.3 节）。8K、Triton 调优前的结果见 9.4 节。 |
| Triton 基线调优 | 按 V4.1 每 rank 的形状调 Triton 32×32 GEMM 的配置（含 AMD 参数和 split-K）：M = 16384 快 3.0–3.5 倍，M = 1 快 1.8–12.5 倍。1×32 激活量化改为每个 program 处理多个 group，快约 20 倍。TP4、8K prefill 从 16.2k 提到 25.1k tok/s，GSM8K 86.2%。调优后在 M = 16384 时，S1 的 dense GEMM 仍比 Triton 快 2.0–3.8 倍（shared down 只快 1.1–1.6 倍）。 |
| 为什么 FP8 blockscale 的 prefill 只比 BF16 快约 2% | ① 这些 dense linear 只占 prefill step GPU 时间的 10–12%；attention + indexer、mHC 与 norm、all-reduce、FP8 MoE 在三种配置中完全一样。② 750 W 功耗墙下，MI300X 的 FP8 GEMM 实测只有 BF16 的约 1.6 倍（16384×8192×8192：1064 vs 637 TFLOPS），每 rank 的小形状上 GEMM 本身只有 0.8–1.9 倍。③ FP8 还要多一次激活量化（M = 16384、K = 5120 时 67 µs）。加上量化后单个 GEMM 是 BF16 的 0.75–1.84 倍，按 step 加权 1.2–1.3 倍。见 9.5.4 节。 |
| attention linear 只有 BF16 的 1.34–1.52 倍（ATT） | 按 M = 16384 拆开每个 256×256 tile 的时间：① epilogue 写 C（128 KiB）约 10 µs，期间 MFMA 空闲，K ≤ 2048 时占 12–21%。写的粒度是每条 store 16 行 × 32 B，304 个 CU 同时写，每条 store 被反压 150–200 周期。② 一个 CU 一个 WG，wqkv_a 只有 1.47 轮，CU 忙 77%。③ 主循环 MFMA 效率 90.5–92.7%，prologue 2–3 µs。不写 C 时是 1.5–2.0 倍。epilogue 改为经 LDS 合并写，已合入 pyhip pf1 和 PR #8765（本地 commit 895d0d7f3）：tuned 表的 363 行输出逐位相同，总时间少 2.0%（K ≤ 1024 少 6.5%），V4.1 每 rank 的形状在 M = 16384 时快 1.3–10.6%。BF16 改用整数 RNE 再快 1–4%，代价是一部分 NaN 会变成 ±0 / ±Inf；aiter main 上 gfx942 的 FlyDSL MoE blockscale 等 kernel 已经这样做，因此跟随这个先例（本地 commit 85a479be9）。更小的 tile：128×256 的主循环效率 87–88%，比 256×128（82–83%）高，因为经过 LDS 的数据少；它在多数形状上比 256×128 快 1–6%，但 N = 576 / 1152 时 256×128 的轮数更少。两种 tile 都已作为 tuner 候选加入 PR #8765（kernelId 4–7，本地 commit 1d04410f2）。V4.1 每 rank 的 18 个形状中有 10 个选了小 tile：M = 1024 时快 1.13–1.71 倍，M = 4096 时 wqkv_a 快 1.30 倍；大形状仍是 256×256 最快。PR #8765 替换的 20,667 行 MI300X tuned 行全部重测：只用前两个 commit（不用改表）总时间快 2.7%、几何平均 3.7%（K ≤ 1024 为 9.2%），最慢的一行 0.996；重新调表选 tile 后几何平均 3.8%，534 行选了小 tile（最多快 1.33 倍）；三个 tile 的 BF16 输出全部与 PR head 逐位相同。见 5.6 节。 |

## 1. 格式与约束

### 1.1 V4.1-Flash 的 FP8 GEMM 权重

`config.json` 的 `quantization_config`：`quant_method fp8`、`weight_block_size [32, 32]`、`scale_fmt ue8m0`、`activation_scheme dynamic`、`expert_dtype fp4`。routed expert 是 FP4（不在本文范围），其余 GEMM 是 FP8：

| GEMM | 权重 `[N, K]` | scale `[N/32, K/32]` | prefill 形状（M = token 数） |
|---|---|---|---|
| attn.wq_a | 1280 × 5120 | 40 × 160 | M × 1280 × 5120 |
| attn.wkv | 512 × 5120 | 16 × 160 | M × 512 × 5120 |
| attn.wq_b | 32768 × 1280 | 1024 × 40 | M × 32768 × 1280 |
| attn.wo_a | 8192 × 4096 | 256 × 128 | 8 组 × (M × 1024 × 4096) |
| attn.wo_b | 5120 × 8192 | 160 × 256 | M × 5120 × 8192 |
| shared_experts.w1 / w3 | 2304 × 5120 | 72 × 160 | M × 4608 × 5120（合并） |
| shared_experts.w2 | 5120 × 2304 | 160 × 72 | M × 5120 × 2304 |
| indexer.wq_b / engram.wkv / mtp.main_proj | 4096 × 1280 / 25600 × 6144 / … | 同上 | |

实测（第 0、1、2、5、10、19、20、30、39 层）：scale code 只在 114–121 之间（即 2^-13…2^-6），每个 32×32 块内元素最大绝对值都在 [224, 448]（scale 按 `2^ceil(log2(amax/448))` 选取）；每个张量有最多 241 个 −0（0x80）；没有 NaN。

### 1.2 E4M3FN（OCP / MX）与 E4M3FNUZ（gfx942）

两种格式位布局相同，只是 bias 差 1（7 vs 8）。**同一个字节按 FNUZ 解释，数值正好是按 FN 解释的一半**；对全部 254 个有限编码都成立（含次正规数），FN 的最大值 448（0x7E）在 FNUZ 里是 224，不会溢出。只有两个例外：

- 0x80：FN 中是 −0，FNUZ 中是唯一的 NaN。一个 −0 就会让整条 MFMA 的累加变成 NaN，必须离线改成 0x00；
- 0x7F / 0xFF：FN 的 NaN，转换时直接报错。

所以元素本身"转换"是免费的，×2 合进 scale 即可。

### 1.3 为什么不能照搬 MXFP4 的 fd2 做法

fd2（`fd2_mxfp4_decode.html`）把 group scale 拆成"通道最大值 × 2^-δ"，在运行时用"FP8 字节减 8δ"把 2^-δ 折进操作数。这能精确成立，靠的是 E2M1 只占 4 个 binade，放进 FP8 后还剩 11 个 binade 的余量。

FP8 元素本身已经用满了 FP8 的指数范围（V4.1 的块最大值在 224–448，最小的非零元素可以到次正规区），没有余量：

- 字节减 8δ 只在元素指数域 e > δ 时等于乘 2^-δ。e ≤ δ 时会借位甚至改写符号位。例如 FNUZ 0x0A（≈0.0098）δ=2 得到 0xFA = −160；0x03 δ=1 得到 −176；
- 正确的做法是重新舍入到次正规网格，这在运行时需要每字节转换和舍入，代价远高于 fd2 的 1.125 VALU/值。

另一方面，fd2 必须在运行时解码，是因为 FP4 要保持 4-bit 存储来省带宽。FP8 → FP8 的存储大小不变，**所有转换都可以离线一次做完，运行时零开销**。这是本方案的出发点。

参考：vLLM 的 Humming 在 Hopper（同样没有 block-scale FP8 MMA）上，"把 E8M0 融合进解码"（`use_fused_e8m0_scale`，余量同样是 11 个 binade）只对 E2M1 权重启用；MXFP8 权重原样进 MMA，group scale 在累加器上每 32 K 乘一次（`humming/config/config.py`、`include/humming/mma/wgmma.cuh` 的 `scale_d` 复位与 `wait_and_promote`）。这对应下面的 S0，本文最终没有采用它（见第 6 节）。

## 2. 权重转换

### 2.1 候选方案

记 x 为 E4M3FN 元素值，c 为它所在 32×32 块的 UE8M0 code，真值 w = x · 2^(c−127)。

| 方案 | 做法 | gfx942 kernel |
|---|---|---|
| S0 精确 | 保留 32×32 scale；FN 字节当 FNUZ 用（只修 −0） | 每 32 K 一次在累加器上乘 scale，需要新 kernel（第 6 节） |
| **S1 pow2 128×128** | E = 128×128 块内 16 个 code 的最大值；字节 = RNE_fnuz(x · 2^(c−E) / 2)；块 scale = 2^(E−126) | **PR #8765 pf1 原样可用** |
| S5 pow2 32×128 | 同 S1，E 取 32 行 × 128 K 的最大值 | pf1 小改：ScaleB 按 32 行条带取（每个 lane 的 4 个输出行在同一条带内，仍是 wave 内统一的 SGPR） |
| S3 pow2 per-channel（类 fd2） | E 取整行（整条 K）的最大值；per-N scale 放 epilogue | pf1 小改：ScaleB 移到 epilogue |
| S2 f32 128×128 | 先反量化，再按 128×128 块 amax/240 重新量化 | pf1 原样可用 |

### 2.2 2 的幂折叠的误差分析

以下对 S1、S5、S3 都成立，三者只是 E 取最大值的区域不同（S1 是 128×128 块内的 16 个 code），"块"指该区域。令 δ = E − c，E 是区域内的最大 code，所以 δ ≥ 0。新字节表示 x · 2^-δ / 2（FNUZ 值），块 scale S = 2^(E−126)：

1. **δ = 0 的块**：x/2 的 FNUZ 编码就是原字节（1.2 节），逐位不变（只有 −0 → +0）；
2. **δ > 0 且 x · 2^-δ / 2 ≥ 2^-7（FNUZ 最小正规数）**：指数减 δ，尾数不变，**精确**；
3. **落入次正规区的元素**：RNE 到 2^-10 网格，绝对误差 ≤ 2^-11 · S。块中最大元素 ≥ 224 · 2^(E−127) = 112 · S，所以误差 ≤ 块最大值的 2^-11/112 ≈ 4.4e-6。δ = 0 时落入次正规区的只有 FN 次正规数，它们映射到 FNUZ 次正规网格是精确的。V4.1 的 72 个张量（1.46e9 个元素）实测：1.7e-4 的元素落入次正规区，其中值真正改变的只有 4.0e-5，被冲成 0 的 4.8e-6，误差 / 块最大值的最大值 4.36e-6（达到上界）；
4. **不会溢出**：δ ≥ 0 使 2^-δ ≤ 1；E4M3FN 的最大有限值是 448（更大的 0x7F/0xFF 是 NaN，转换时直接报错），所以 |q| ≤ 448/2 = 224，小于 FNUZ 最大值 240。正规区的 q 本身可精确表示，舍入不会把它推高；舍入只发生在次正规区，方向是下溢。E 必须取最大值：若某个小块 δ = −1，448 会变成 448 > 240，FNUZ 没有 Inf，结果是 0x80（NaN）。V4.1 全部 72 个张量转换后 max |q| = 224，没有 NaN。块 scale 2^(E−126) 要求 E ≤ 253 才不溢出 FP32，转换时会检查（V4.1 的 E 只有 114–121）。

S2 的问题在于 scale 不是 2 的幂：每个元素的尾数都要重新舍入到 3 位，相当于再加一次完整的 FP8 量化噪声（约 2.5e-2）。

S1、S3、S5 的差别只在于 E 取哪个区域的最大值：区域越小，δ 越小，落入次正规区的元素越少。S5 的区域是 S1 和 S3 的子集，所以 S5 一定最准；S1 和 S3 谁好取决于 scale 主要沿 N 变还是沿 K 变。V4.1 多数权重的 scale 沿整行 K（40–256 个 group）的跨度比沿 N（128 行内 4 个条带）大，所以 S1 好于 S3；wq_b 的 K 只有 40 个 group，两者相当。

### 2.3 V4.1-Flash 实测（权重级）

相对 Frobenius 误差 ‖W' − W‖/‖W‖，W 为 S0 精确值；每类 GEMM 取 9 层中的最大值（`accuracy_dsv41.py`）：

| GEMM | N × K | code 范围 | 最多 −0 | max δ S1/S5/S3 | S1 | S5 | S3 | S2 |
|---|---|---|---|---|---|---|---|---|
| wq_a | 1280×5120 | 114–117 | 32 | 2/2/2 | 9.8e-8 | 4.8e-8 | 2.2e-7 | 2.6e-2 |
| wkv | 512×5120 | 114–118 | 21 | 3/3/3 | 1.8e-7 | 9.8e-8 | 4.2e-7 | 2.7e-2 |
| wq_b | 32768×1280 | 114–118 | 202 | 3/2/2 | 1.7e-7 | 9.2e-8 | 1.6e-7 | 2.5e-2 |
| wo_a | 8192×4096 | 114–118 | 174 | 3/3/3 | 2.2e-7 | 1.5e-7 | 4.4e-7 | 2.5e-2 |
| wo_b | 5120×8192 | 114–117 | 241 | 2/2/2 | 1.3e-7 | 5.8e-8 | 2.3e-7 | 2.6e-2 |
| w1 | 2304×5120 | 114–119 | 100 | 4/4/5 | 3.7e-7 | 1.7e-7 | 1.1e-6 | 2.6e-2 |
| w3 | 2304×5120 | 114–119 | 79 | 4/4/4 | 3.7e-7 | 2.0e-7 | 1.3e-6 | 2.6e-2 |
| w2 | 5120×2304 | 114–121 | 78 | 6/5/5 | 3.9e-6 | 1.7e-6 | 4.7e-6 | 2.6e-2 |

### 2.4 实现与开销

```python
from pyhip.contrib.flydsl.gemm_mxfp8_gfx942 import prepare_mx_fp8_linear, gemm_mxfp8_gfx942

# 离线，每层一次：weight E4M3FN [N, K]，scale UE8M0 [N/32, K/32]（OCP MXFP8 用 scale_block_n=1）
w_fnuz, w_scale, pre = prepare_mx_fp8_linear(weight, scale, scale_block_n=32, preshuffle_b=True)
# 运行时：x 为 BF16 [M, K]
out = gemm_mxfp8_gfx942(x, w_fnuz, w_scale, pre)
```

- `convert_mx_fp8_weight` 是 GPU 上的 torch 张量运算（按 4096 行分块），并做以下检查：K % 128 == 0、scale 形状、权重 NaN、scale 0xFF、块 scale 不超出 FP32 范围（E ≤ 253）。N 不是 128 的倍数时，尾块用实际存在的行求最大值；
- 存储：权重字节数不变；scale 从 `[N/32, K/32]` u8 变成 `[N/128, K/128]` f32，缩小到 1/4；
- 耗时（含 preshuffle）：wq_b 1.1 ms，wo_b 0.9 ms，engram.wkv（25600×6144）2.0 ms；
- 单测（`test_mxfp8_gfx942.py`）覆盖：δ=0 的块逐字节不变；正规区逐值精确、次正规区误差 ≤ 2^-11 · S；NaN 拒绝；32×32 和 1×32 两种 scale 布局。

## 3. 激活

V4.1 在原生平台上的动态激活量化对应 1×32 UE8M0（MXFP8）。gfx942 的 pf1 kernel 每 128 K 乘一次 A scale，所以用 1×128。比较三种 1×128/1×32 方案（同样以 bf16 激活 × 精确权重为参考）：

| 激活方案 | 定义 |
|---|---|
| A1（采用） | 1×128，scale = amax/240（FP32），E4M3FNUZ |
| A2 | 1×128，scale = 2^ceil(log2(amax/240))（UE8M0），E4M3FNUZ |
| A3（原生 MX） | 1×32，scale = 2^ceil(log2(amax/448))（UE8M0），E4M3FN |

- **A2 与 A3 的误差完全相同**：2 的幂 scale 不改变尾数，组大小只决定哪些值落入次正规区，而 FP8 的正规数覆盖约 15 个 binade，激活基本碰不到次正规区。所以 1×32 相对 1×128 并没有精度优势；
- **A1 比 A3 更准**：FP32 scale 让每组最大值正好映射到 240，最大元素精确表示。对重尾分布（w2 的 SiLU·up 输入）和有离群通道的输入，GEMM 结果主要由大元素决定，这一点影响明显（见第 4 节）；
- 实现：aiter `per_group_quant_hip(x, dtypes.fp8, group_size=128, transpose_scale=True)`，scale 在内存中已经是 kernel 要的 `[K/128, M]`。8192×5120 BF16 耗时 42.9 µs，wq_a 和 wkv 共用同一份量化结果；后续应和 RMSNorm 融合；
- 如果上游给的已经是 1×32 MXFP8 激活，可以用第 2 节同样的 2 的幂折叠转成 1×128（误差界相同），但从 BF16 直接量化更好（A1 优于 A2/A3）。

## 4. GEMM 级精度（真实权重 + 代理激活）

激活构造（没有真实 hidden state，用 checkpoint 中的 norm 和上游权重串成真实形状的链路）：RMSNorm(高斯) × `attn_norm`/`ffn_norm` γ → wq_a、wkv、w1、w3；wq_a 输出经 `q_norm` → wq_b；w1/w3 输出经 SiLU·up（swiglu_limit 10）→ w2；wo_a 输入为高斯，其输出 → wo_b。"离群"版本把 4 个 hidden 通道放大 100 倍。M = 512 token，9 层取最大值。

误差指标是整个输出矩阵的相对 L2 误差 rel = ‖Y − Y_ref‖_F / ‖Y_ref‖_F，不是绝对误差。Y_ref 是 fp64 下 bf16 激活（不量化）× S0 精确权重，所以下表包含激活 FP8 量化本身的误差。换算成 `calc_diff = 1 − 2Σxy/Σ(x²+y²) = Σ(x−y)²/Σ(x²+y²) ≈ rel²/2`：rel 2.56e-2 ≈ calc_diff 3.3e-4。

Y 是各列对应路径的 GEMM 输出（M × N 矩阵，例如 wq_b 是 512 × 32768）。仿真列把量化后的激活和权重反量化，再用 fp64 相乘，只反映量化误差；"实测 kernel"列是 GPU 上真实的 BF16 输出，另外还包含 FP32 累加和 BF16 舍入。

| GEMM | 原生 MX A3×S0 | A1×S0 | **A1×S1（本方案）** | A1×S2 | **实测 kernel** | 离群：A3×S0 | 离群：A1×S1 | 离群：kernel |
|---|---|---|---|---|---|---|---|---|
| wq_a | 2.66e-2 | 2.56e-2 | 2.56e-2 | 3.65e-2 | 2.56e-2 | 2.72e-2 | 1.29e-2 | 1.30e-2 |
| wkv | 2.66e-2 | 2.56e-2 | 2.56e-2 | 3.68e-2 | 2.56e-2 | 2.72e-2 | 1.30e-2 | 1.31e-2 |
| wq_b | 2.54e-2 | 2.44e-2 | 2.44e-2 | 3.43e-2 | 2.44e-2 | 2.55e-2 | 2.44e-2 | 2.44e-2 |
| wo_a | 2.67e-2 | 2.56e-2 | 2.56e-2 | 3.58e-2 | 2.56e-2 | 2.67e-2 | 2.56e-2 | 2.56e-2 |
| wo_b | 2.67e-2 | 2.56e-2 | 2.56e-2 | 3.62e-2 | 2.57e-2 | 2.67e-2 | 2.56e-2 | 2.57e-2 |
| w1 | 2.67e-2 | 2.56e-2 | 2.56e-2 | 3.61e-2 | 2.56e-2 | 2.76e-2 | 1.26e-2 | 1.27e-2 |
| w3 | 2.67e-2 | 2.56e-2 | 2.56e-2 | 3.63e-2 | 2.56e-2 | 2.75e-2 | 1.27e-2 | 1.28e-2 |
| w2 | 2.60e-2 | 2.27e-2 | 2.27e-2 | 3.38e-2 | 2.27e-2 | 2.61e-2 | 2.29e-2 | 2.30e-2 |

只看权重转换（激活保持 bf16）：S1 让 GEMM 输出多出 ≤ 3.9e-6（w2）、其余 ≤ 4e-7；S3 ≤ 4.8e-6；S2 ≈ 2.5e-2。

结论：

- A1×S1 与 A1×S0 在三位有效数字内相同，权重转换对 GEMM 精度没有可见影响；
- gfx942 路径（A1×S1）的误差不高于原生 MX 路径（A3×S0），离群输入时只有它的一半；
- "实测 kernel"列是 `gemm_mxfp8_gfx942` 在 GPU 上的真实输出（aiter HIP 量化 + pf1 kernel + RNE BF16），与仿真的 A1×S1 一致，差别来自 BF16 输出舍入；
- 输出舍入的影响（4096 × 5120 × 2048，randn，5.6 节）：RNE 本身的误差 rel L2 为 1.66e-3。截断是 3.30e-3，并有 −2.8e-3 的系统偏差（输出整体向零缩小）。加上激活量化后，截断只让总误差从 2.557e-2 增加到 2.573e-2（+0.6%），但偏差的符号一致，不会像随机误差那样在累加中抵消；
- 局限：代理激活不是真实 hidden state，最终结论需要端到端评测（如 GSM8K / MMLU）确认。

## 5. Prefill kernel：PR #8765 的 2x4-LDS pf1

### 5.1 kernel 与接口

256×256×128 tile，8 个 wave 排成 2×4（`wave_m = wave // 4` 负责 128 行，`wave_n = wave % 4` 负责 64 列）；A、B 都经 VGPR 拷入 XOR swizzle 的 64 KiB LDS，提前一个阶段加载（pf1）。两组 wave（0–3、4–7）错开一个 barrier：一组做 MFMA 时另一组做访存。每个 128-K 块在 `partial` 上做 4 条 `v_mfma_f32_16x16x32_fp8_fp8`，再用一条 FP32 FMA 乘 `ScaleA × ScaleB` 累加到 `accum`。

接口：`x` FNUZ `[M, K]`、`x_scale_t` `[K/128, M]`、`weight` FNUZ `[N, K]`（plain 或 `shuffle_weight(layout=(16, 16))`）、`w_scale` `[ceil(N/128), K/128]`，输出 BF16。限制：N % 16 == 0，K % 128 == 0，M 任意。

本次对 pf1 的修改（`compile_gemm_a8w8_blockscale_gfx942_2x4_lds_pf1(N, K, preshuffle_b, early_barrier=1, rne=True, stamps=False)`）：

| 选项 | 作用 |
|---|---|
| `early_barrier=1`（默认） | compute 结束的 barrier 提前到最后一条 MFMA 之前，见 5.3。运算顺序不变，输出逐位相同（有测试） |
| `rne=True`（默认） | BF16 输出改为就近舍入（原来对正规数是向零截断）。非 NaN 值与 PR #8765、PyTorch 逐位相同，个别 NaN 位模式会变成 ±0 / ±Inf（5.6 节） |
| `stamps` | 可选的 hot-loop 计时（5.2）；不开时额外的指针参数不被使用 |

### 5.2 hot-loop MFMA 效率怎么测

rocprofv3 的 `MfmaUtil = ΣSQ_VALU_MFMA_BUSY_CYCLES / (GRBM_GUI_ACTIVE × SIMD 数)` 统计的是整个 kernel，包含 prologue、epilogue、尾波和空闲 CU，理想形状上只有 72–85%（K 越大越高），而且 GUI_ACTIVE 有离群值，不能代表 hot loop。

改用 kernel 内计时：`stamps=True` 时每个 wave 在 K 循环前后各读一次 `s_memtime`（SCLK 周期）和 `s_memrealtime`（100 MHz）。每个 SIMD 驻留 2 个 wave，每个 wave 每个 128-K 块发 128 条 MFMA、每条 16 周期，所以：

hot-loop MFMA 效率 = 4096 × (K/128) / 循环周期数，循环 SCLK = Δmemtime / Δmemrealtime × 0.1 GHz。

用这个方法测 4096×4096×16384（preshuffled，early_barrier=0）得到 94.4%，与 PR #8765 表中的 94.5% 一致。

### 5.3 调优：early barrier

每个 packet 的末尾，正在计算的那组 wave 执行 barrier，另一组 wave 被放行开始计算。原来的 barrier 在最后一条 MFMA 和 FMA 之后，另一组的第一条 MFMA 要等 barrier 的往返延迟，两组交替一次就在 MFMA 管线上留下一个空泡，每个 128-K 块 8 次。

最后一条 MFMA 只读寄存器（A/B 操作数早已从 LDS 读完），所以把 barrier 提前到它前面不改变任何 LDS 读写顺序，也就没有 hazard。另一组的 MFMA 会直接排在这条 MFMA 之后进入同一个 SIMD 的矩阵单元，空泡消失。这和 PyHIP asm 版 v25 对 preshuffled B 做的调整是同一个思路，这里对两种 B 布局都适用。提前 2 条与提前 1 条效果相近（preshuffled 略差），默认取 1。

结果（`bench_mxfp8_gfx942.py`，GPU 6，TFLOPS 取 CUDA graph 回放中位数）：

| 形状 | B 布局 | hot-loop 效率 eb=0 → eb=1 | TFLOPS eb=0 → eb=1 | 循环 SCLK |
|---|---|---|---|---|
| 理想 4864×4096×8192（304 tile = 每 CU 一个） | plain | 92.9% → 94.4% | 1084 → 1101 | 0.91–0.93 GHz |
| | preshuffled | 94.2% → **95.6%** | 1093 → 1109 | 0.91–0.92 GHz |
| 理想 4864×4096×16384 | plain | 92.8% → 94.3% | 1108 → 1122 | 0.93–0.95 GHz |
| | preshuffled | 94.4% → **95.8%** | 1114 → 1114 | 0.88–0.92 GHz |
| 4096×4096×16384 | plain | 92.8% → 94.2% | 1077 → 1094 | 1.05 GHz |
| | preshuffled | 94.4% → **95.8%** | 1081 → 1090 | 1.02–1.04 GHz |
| 8192×8192×16384 | plain | 93.1% → 94.5% | 1044 → 1052 | 1.01–1.08 GHz |
| | preshuffled | 94.4% → **95.8%** | 1052 → 1056 | 1.00–1.07 GHz |

### 5.4 功耗墙

上表 hot-loop 效率提高了约 1.4 个点，TFLOPS 却只变化 0–1.5%，原因是 SCLK：

- 用 `amd-smi` 采样持续运行的理想形状（preshuffled，14 s）：两种设置的 socket 功耗都是 750 W（MI300X 上限），持续吞吐 1086.6 TFLOPS（eb=0）vs 1087.9 TFLOPS（eb=1）；
- kernel 内测得的循环 SCLK 在大形状上只有 0.88–1.08 GHz，只占 304 CU 一小部分的小形状（如 wkv，64 个 WG）则在 2.0 GHz 左右。

也就是说，FP8 GEMM 在 MI300X 上 hot loop 达到约 95% 后已经受功耗限制，每个周期多做的 MFMA 被降频抵消。继续提高墙钟吞吐，需要降低每 FLOP 的能耗（例如减少每条 MFMA 对应的 LDS/VMEM 字节数），而不是继续压空泡。

### 5.5 V4.1-Flash prefill 形状（M = 8192，early_barrier = 1）

| GEMM | M×N×K | plain：TFLOPS / hot-loop | preshuffled：TFLOPS / hot-loop | 说明 |
|---|---|---|---|---|
| wq_a | 8192×1280×5120 | 795 / 91.2% | 791 / 94.1% | 160 个 WG，CU 占用 53% |
| wkv | 8192×512×5120 | 419 / 79.2% | 428 / 95.2% | 64 个 WG，CU 占用 21% |
| wq_b | 8192×32768×1280 | 842 / 92.0% | 845 / 91.4% | K 只有 10 个块，prologue/epilogue 占比大 |
| wo_a（单组） | 8192×1024×4096 | 673 / 93.8% | 680 / 95.0% | 128 个 WG；实际 8 组应合成一次 launch |
| wo_b | 8192×5120×8192 | 894 / 95.7% | 908 / 94.3% | |
| w1‖w3 | 8192×4608×5120 | 1060 / 95.5% | 1066 / 94.1% | |
| w2 | 8192×5120×2304 | 768 / 94.8% | 785 / 93.4% | |

除 wq_a（慢 0.5%，在测量噪声内）外，preshuffled B 都更快，建议统一 preshuffle。N 较小的 wq_a、wkv、wo_a 受 256×256 tile 的 CU 占用率限制，不是 hot loop 的问题。后续可以：wo_a 的 8 组做成一次 batched launch（1024 个 WG）；wq_a 与 wkv 共用输入可合并成 N = 1792；小 N 形状加 split-K 或 128 宽的 tile。

### 5.6 sglang 每 rank 形状的 ATT 分析（M = 16384）

问题：9.5.2 节中，attention 相关的 linear（wqkv_a、wq_b、wo_b、indexer.wq_b）S1 只比 BF16 展开快 1.35–1.48 倍，明显低于大形状上的 1.7 倍。这里把 aiter PR #8765 kernel 每个 256×256 tile 的时间拆开，用了两种方法。

**ATT**（rocprofv3 `--att`）：
- 追踪一个 CU 上全部 wave 的每条指令，decoder 用 rocprof-trace-decoder 0.1.6；
- 连续跑 200 次，追踪第 199 次；
- [att_analyze.py](scripts/att/att_analyze.py) 按 WG 统计三段时间：
  - prologue：WG 开始 → 第一条 MFMA；
  - 主循环：第一条 → 最后一条 MFMA；
  - epilogue：最后一条 MFMA → WG 结束。
- 主循环 MFMA 效率 = 每个 SIMD 上的 MFMA 周期 / 主循环周期，每条 MFMA 按 16 周期算。

**kernel 内时间戳**：
- 用 [pf1_probe.py](scripts/att/pf1_probe.py)，它是 pyhip pf1 的实验副本，early_barrier = 0 时与 PR #8765 kernel 同速；
- 每个 wave 在 4 个时刻读 s_memtime / s_memrealtime：入口、K 循环前、K 循环后、C 写完（vmcnt(0)）后；
- 覆盖所有 WG，取连续运行的稳态（[probe_bench.py](scripts/att/probe_bench.py)）。

ATT 追踪的那次 dispatch 前后有间隙，时钟偏高（1.2–1.4 GHz，稳态约 0.97 GHz）。因此下表的 µs 取自时间戳，指令级的原因取自 ATT。原始输出 `att_pf1_m16384.txt` 未保留。

GPU 7，preshuffled B，CUDA graph 计时，不含激活量化。prologue / 主循环 / epilogue 是每个 WG 的平均时间及其占 WG 时间的比例。CU 忙 = 所有 WG 时间之和 / (304 × kernel 时间)：

| GEMM（N × K） | tile 数（轮数） | PR #8765 µs（TFLOPS） | BF16 µs（TFLOPS） | FP8 / BF16 | prologue | 主循环（MFMA 效率） | epilogue | CU 忙 |
|---|---|---|---|---|---|---|---|---|
| wqkv_a 1792 × 5120 | 448（1.47） | 324.6（926） | 453.9（662） | 1.40 | 2.4 µs（1.4%） | 158.4 µs（92.7%） | 9.7 µs（5.7%） | 77.0% |
| wq_b 8192 × 1280（TP4） | 2048（6.74） | 401.6（856） | 612.1（561） | 1.52 | 2.4 µs（4.1%） | 45.1 µs（92.3%） | 10.7 µs（18.4%） | 93.2% |
| wo_b 5120 × 2048（TP4） | 1280（4.21） | 398.0（863） | 566.5（607） | 1.42 | 2.7 µs（3.1%） | 72.9 µs（91.9%） | 10.0 µs（11.6%） | 87.7% |
| indexer.wq_b / TP8 wq_b 4096 × 1280 | 1024（3.37） | 222.6（772） | 317.7（541） | 1.43 | 2.1 µs（3.8%） | 43.9 µs（92.3%） | 10.4 µs（18.4%） | 86.8% |
| wo_b 5120 × 1024（TP8） | 1280（4.21） | 239.5（717） | 322.1（533） | 1.34 | 2.5 µs（5.2%） | 36.2 µs（90.5%） | 10.2 µs（20.8%） | 85.9% |
| 参考 8192 × 8192 | 2048（6.74） | 1936（1136） | 3347（657） | 1.73 | 3.2 µs（1.2%） | 250.6 µs（94.0%） | 14.6 µs（5.4%） | 93.2% |

主循环的 SCLK 为 0.95–0.98 GHz（参考形状 1.13 GHz），两种 GEMM 都顶在 750 W 功耗墙。

**1. epilogue（写 C）是 K 短的形状的主要损失**

每个 WG 要写 256×256 的 BF16 结果，即 128 KiB，耗时约 10 µs，期间这个 CU 上没有 MFMA。K ≤ 2048 时主循环只有 36–73 µs，所以 epilogue 占 WG 时间的 12–21%。

做了一个对照：把 C 的写放进运行时不成立的分支，计算不变。K ≤ 2048 的形状 kernel 快 15–25%（wqkv_a 快 7%），FP8 / BF16 变成 1.67–2.04 倍（wqkv_a 为 1.51 倍）。

ATT 看到的原因：

- **写的粒度细**：每个 wave 发 32 条 `buffer_store_dwordx2`。每条写 16 行，每行 32 B（4 个 lane 各写一行中连续的 4 个 BF16）。一个 128 B 的 cache line 由 4 个 wave 各写 32 B。
- **所有 CU 同时写**：一个 CU 只能驻留 1 个 WG（64 KiB LDS，每个 SIMD 2 个 wave、每个 wave 256 个 VGPR）。各 tile 的计算时间相同，所以同一轮的 304 个 WG 几乎同时进入 epilogue，一起写 39 MB。
- **结果是写被反压**：每条 store 发射时等待 150–200 周期。第二组 wave 的第二条 store 要等约 8000 周期，因为第一组的 store 已经占满了队列。整个 epilogue 的等效写带宽约 2.7 TB/s，而 `fill_` 能到 4.5 TB/s。
- **改缓存策略没有用**：nt 慢 1–9%，sc1 慢 5–20%（[store_aux_bench.py](scripts/att/store_aux_bench.py)）。部分写的 cache line 需要在 L2 里合并，绕过 L2 反而更慢。

**2. 尾轮（wave quantization）**

一个 CU 只放一个 WG，tile 数又不是 304 的整数倍，最后一轮有 CU 空闲。wqkv_a 只有 448 个 tile（1.47 轮），第二轮一半的 CU 空闲，CU 忙只有 77%，这是 wqkv_a 的主要损失。其他形状为 86–93%。

**3. 主循环本身：90.5–92.7%**

损失来自两组 wave 交替时的 barrier 往返，以及零星的发射空泡：ATT 显示约 20% 的 MFMA 前面有 4–30 周期的空隙。early barrier（5.3 节）能把主循环效率提高约 1.4 个点，但在这些形状上 kernel 时间的变化不到 1%，被功耗墙下的降频抵消了。

**4. prologue：2–3 µs（1–5%）**

这段时间在读第一个 K 块的 A/B 并写入 LDS，同样没有与计算重叠。

**5. 对比 BF16 hipBLASLt**（ATT，wq_b 形状）

- tile 为 256×160×64，每个 CU 同样只有 1 个 WG；
- epilogue 先经过 LDS，再用 `buffer_store_dwordx4 nt` 写成连续的行。每个 WG 写 80 KiB，约 8000 周期，只占 wave 时间的 11%；
- CU 的 MFMA 忙为 69.9%，FP8 kernel 是 60.0%。

BF16 的主循环是 FP8 的 2 倍长，同样大小的固定开销（epilogue、prologue、尾轮）占比就只有一半，FP8 的加速比因此被稀释。

**改进实验：epilogue 经 LDS 合并写**（`pf1_probe.py` 的 `coalesced_c`，[coalesced_bench.py](scripts/att/coalesced_bench.py)）

做法：主循环结束后 LDS 已经空闲，分两次、每次 128 行，把 BF16 结果写进 64 KiB 的 LDS。8 字节块按行做 XOR 交错，既避免 bank 冲突，又保持 16 字节对齐。然后每条 `buffer_store_dwordx4` 写两行完整的 512 B。

输出与 PR #8765 逐位相同（含 M、N 尾块）。epilogue 从约 10 µs 降到 6–8 µs：

| GEMM（N × K） | PR #8765 µs | 合并写 µs | 提升 | FP8 / BF16 |
|---|---|---|---|---|
| wqkv_a 1792 × 5120 | 324.6 | 319.2 | 1.7% | 1.40 → 1.42 |
| wq_b 8192 × 1280 | 401.6 | 371.8 | 8.0% | 1.52 → 1.65 |
| wo_b 5120 × 2048 | 398.0 | 378.4 | 5.2% | 1.42 → 1.50 |
| 4096 × 1280 | 222.6 | 208.0 | 7.0% | 1.43 → 1.53 |
| wo_b 5120 × 1024 | 239.5 | 220.8 | 8.5% | 1.34 → 1.46 |
| shared down 5120 × 640（TP4） | 176.6 | 154.8 | 14.1% | 1.31 → 1.49 |

合并写之后，剩下的差距主要是 HBM 写本身：所有 CU 在同一时刻写，而 wq_b 的 268 MB 输出按 4.5 TB/s 算也要 60 µs，约占 kernel 时间的 15%。要藏掉这部分，C 的写必须与下一个 tile 的 MFMA 重叠，例如做成 persistent kernel，并让各 CU 的 tile 错开相位，这需要重新设计 kernel。

wqkv_a 的尾轮可以改用 256×128 的 tile（896 个 tile，2.95 轮），或者对最后一轮做 stream-K。256×128 的结果见本节最后。

**合入 pyhip pf1 与 PR #8765**

- pyhip pf1：`coalesced_c=True` 为默认值，`False` 保留原来的直接写；
- PR #8765：本地 commit 895d0d7f3（/tmp/aiter_pr8765 的分支 gfx942-blockscale-epilogue-tiles，基于 PR head d65d54b75；同样内容的补丁是 `aiter_pr8765_coalesced_epilogue.patch`），算法与 pyhip 相同，支持 BF16 / FP16 输出。按 aiter CI 的设置用 black 和 ruff 0.16.0 检查通过。还没有推到 PR #8765 本身。

回归测试按 PR 描述的方法，脚本是 `pr8765_regression.py`：
- 旧 kernel 是 PR head 的源码，新 kernel 是本地改动；
- 输入用 tuner 的 `generate_data`（seed 0）。errRatio 是 `checkAllclose`（rtol = atol = 1e-2）相对 tuner `run_torch` 的不一致比例；
- 用 `run_perftest` 计时（参数轮换，冷缓存），新旧交替 3 轮，各取最快的一轮；
- 测的行：
  - PR 的 4 个 headline 形状；
  - V4.1 每 rank 的 7 个形状，M = 4096 和 16384；
  - 19 个 tuned CSV 中 MI300X（cu_num 304）的 FlyDSL 行，每表最多 24 行，按 (N, K, M) 排序后均匀抽取；
  - 共 363 行。

精度：
- 363 行的输出全部与 PR head 逐位相同，errRatio 都是 0，calc_diff ≤ 8.9e-9；
- `exact` 模式：7 个带 M / N 尾块的形状 × 2 种 B 布局 × BF16 / FP16，共 28 项。全部逐位相同，C 之后的保护区没有被写，C 的每个元素都写到了；
- PR 的单测 `op_tests/test_gemm_a8w8_blockscale.py`：4 组 (N, K) × 7 个 M × 2 种 B 布局 × 2 种数据分布，共 112 行。每行的 flydsl err 都等于 ck err，最大 5.9e-6；
- sglang S1 单测通过（FlyDSL 与 CK 逐位相同）。

性能（旧 / 新，> 1 表示变快）：

| 范围 | 行数 | 总时间之比 | 几何平均 | 最小 / 最大 |
|---|---|---|---|---|
| 全部（437.5 → 429.0 ms） | 363 | 1.020 | 1.028 | 0.946¹ / 1.143 |
| K ≤ 1024 | 30 | 1.069 | 1.082 | 1.033 / 1.143 |
| 1024 < K ≤ 2048 | 72 | 1.049 | 1.044 | 1.003 / 1.096 |
| 2048 < K ≤ 4096 | 101 | 1.023 | 1.026 | 0.990 / 1.069 |
| K > 4096 | 160 | 1.013 | 1.013 | 0.946¹ / 1.131 |

¹ 有 4 行低于 0.985。逐行复测 6 轮（交替）后都是 1.015–1.022，原来的结果是噪声。

- 按表计算的总时间之比为 1.003（dsv3 bpreshuffle，K = 7168）到 1.067（dsv4 plain，只有 1 行）；
- PR 的 headline 形状（K = 16384）变化在 ±1.6% 以内，属于噪声；
- V4.1 每 rank 的形状在 M = 16384 时快 1.3–10.6%；
- 每张表和每一行的数据见 `pr8765_coalesced_tile128.txt` 和 `pr8765_regression.json`。

计时方法对结果有影响：
- tuner 的数据是 rand/10，全为正数，取值范围窄，功耗比 randn/4 低，kernel 快约 8%；
- CUDA graph 连续 launch 与 `run_perftest` 测得的提升也差几个百分点。例如 wq_b 用 graph + randn 是 1.042，用 `run_perftest` + tuner 数据是 1.029。

因此这里的提升比上面的实验表小。另一个原因是那张表比较的是 pyhip 实验 kernel，它的 BF16 转换更便宜（见下一段）。

**BF16 转换**

PR kernel 用 `acc.to(BFloat16)` 转换。gfx942 没有 `v_cvt_pk_bf16_f32`，LLVM 把它展开成：
- 每个元素：`v_bfe_u32` + `v_add3_u32` + `v_cmp_o_f32` + `v_cndmask_b32`（后两条是 NaN 判断）；
- 每两个元素再加一条 `v_perm_b32`；
- 合计每个元素 4.5 条 VALU，一个 tile 里每个 lane 要转 128 个元素。

pyhip 的 `pack_bf16x2_rne` 只用整数加法舍入（取 bits + 0x7FFF + bit16 的高 16 位），每个元素 2.5 条。三种转换的对比用 `bf16_rounding_check.py` 测：
- 全部 2^32 个 FP32 位模式与 PyTorch `.to(bfloat16)` 比较；
- GEMM 输出与量化后操作数的 FP64 结果比较（4096 × 5120 × 2048，randn）；
- 在 kernel 输入中注入 NaN。

| | 做法 | 非 NaN 的位模式 | GEMM 输出误差 | NaN 的位模式 |
|---|---|---|---|---|
| 截断（PyHIP 的 `uni_cvt_pk_bf16_f32`，pyhip `rne=False`） | 用 FP32 加法加上位模式 0x8000（一个 2^-134 的次正规数），再取高 16 位。对正规数这个加法不起作用，等于向零截断 | 50.0% 与 PyTorch 不同 | rel L2 3.30e-3，偏差 −2.81e-3，正确舍入的只有 50.1% | 全部保持 NaN |
| 整数 RNE（pyhip `rne=True`，实验补丁） | bits + 0x7FFF + bit16，取高 16 位 | 全部与 PyTorch 相同 | rel L2 1.66e-3，偏差 −2.5e-6，正确舍入 99.99% | 16,777,214 个中有 65,536 个变成 ±Inf，65,536 个变成 ∓0 |
| LLVM RNE（PR #8765 的 `acc.to(BFloat16)`） | 同上，另加 NaN → 0x7FC0，与 PyTorch c10 的 `round_to_nearest_even` 相同 | 全部相同 | 与整数 RNE 逐位相同 | 全部变成 0x7FC0 |

整数 RNE 出错的 NaN 有两类：
- 变成 ±Inf 的是 payload 只在低 16 位的 signaling NaN（0x7F800001–0x7F808000 及对应的负数）；
- 变成 ∓0 的是高 16 位为 0x7FFF / 0xFFFF、低 16 位 ≥ 0x8000 的 NaN。加 0x8000 的进位穿过全 1 的尾数和指数，进到符号位（0x7FFF8000 → 0x80000000）或溢出 32 位（0xFFFF8000 → 0）。

所以 quiet NaN 也不一定安全。在 kernel 里注入 NaN（M = N = K = 256）的结果：
- FP8 数据中的 NaN（FNUZ 0x80）经过 MFMA 后是 0xFFC00000；scale 为 canonical NaN，或为 signaling NaN（乘法会把它变成 quiet NaN）时，三种转换都输出 NaN；
- 但硬件的乘法和 FMA 会保留 NaN 的 payload。FP32 scale 为 0x7FFFFFFF 或 0xFFFFFFFF（例如用 0xFF 填充的未初始化内存）时，受影响的 32768 个输出在整数 RNE 下全部变成 −0 / +0；LLVM RNE 输出 0x7FC0，截断输出 0x7FFF / 0xFFFF，都是 NaN。

S1 流程的 scale 都是算出来的：权重是 2^(E−126)，激活是 amax/240。来自 BF16 数据的 NaN 低 16 位为 0，不会进位。因此只有 scale 内存本身出错时才会遇到，但这时整数 RNE 会把错误掩盖成 0。要让 NaN 正确，必须用原值判断再选择（LLVM 的 `v_cmp_o_f32` + `v_cndmask_b32`），因为只看加法结果，无法区分 NaN 进位得到的 ±0 和真正的 ±0。

整数 RNE 放进 PR kernel，在合并写的基础上还能再快 1–4%，这部分收益正好来自去掉 NaN 判断：
- 实验补丁是 `aiter_pr8765_bf16_integer_rne.patch`，打在合并写补丁之上。后来按下面 aiter main 的先例，改成了本地 commit 85a479be9；
- 测量用 `epilogue_variants.py`，M = 16384，preshuffled B；
- 三种 kernel 的输出逐位相同（数据中没有 NaN）。

| GEMM（N × K） | graph + randn：PR head µs | 合并写 | + 整数 RNE | run_perftest + tuner 数据：PR head µs | 合并写 | + 整数 RNE |
|---|---|---|---|---|---|---|
| wqkv_a 1792 × 5120 | 325.0 | 321.5（1.011） | 320.6（1.014） | 304.1 | 299.5（1.015） | 297.9（1.021） |
| wq_b 8192 × 1280 | 403.9 | 385.1（1.049） | 378.7（1.067） | 379.3 | 369.2（1.027） | 359.7（1.054） |
| wo_b 5120 × 2048 | 399.3 | 384.6（1.038） | 379.4（1.053） | 362.8 | 345.4（1.050） | 338.7（1.071） |
| 4096 × 1280 | 223.5 | 214.4（1.042） | 212.2（1.053） | 211.7 | 200.1（1.058） | 195.6（1.082） |
| wo_b 5120 × 1024 | 241.6 | 224.0（1.079） | 220.0（1.098） | 229.9 | 219.5（1.047） | 210.8（1.091） |
| shared down 5120 × 640 | 174.6 | 157.3（1.110） | 151.8（1.150） | 169.0 | 152.2（1.110） | 148.5（1.138） |
| 8192 × 8192 | 2043.8 | 2023.0（1.010） | 2010.0（1.017） | 1894.8 | 1855.8（1.021） | 1853.5（1.022） |

加上整数 RNE 后，结果与上面 pyhip 实验 kernel 的表基本一致，例如 wq_b 6.7%（实验表 8.0%）、shared down 15.0%（实验表 14.1%）。

**aiter main 上的 BF16 舍入**（origin/main 9f4fc739a，2026-12-16）

| 做法 | 用在哪里 |
|---|---|
| 整数 RNE，不判断 NaN | FlyDSL gfx942 FP8 blockscale MoE 的 epilogue（`moe_a8w8_blockscale_gfx942/helpers.py` 的 `pack_bf16x2_rne`，#9366，2026-12-15；注释只提到 ±Inf，没有提到 ±0）；`csrc/cpp_itfs/pa/pa_common.cuh` 与 `csrc/include/attention_common.cuh`（注释是 "BF16 RNE with no nan/inf check"）；dsv4_dequant_gather_k.cu、kpool_compress.cu、mla/opus_mla_decode_fwd.cu；FlyDSL 的 layernorm（非硬件路径）、mhc_seam 快路径、qsa/sparse_prefill_common.py、moe_gemm_2stage 的 `_SIMPLIFIED_BF16_RTE` |
| 整数 RNE，判断 NaN | CK blockscale split-K reduce、fused_indexed_gated_residual.cu、mhc_post_pre_gfx950.cu、opus.hpp 的 mode 5、rope_common.h |
| CK 的 `CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT`（optCompilerConfig.json） | cktile GEMM 模块为 5（standard_cnan：RNE，NaN 输出 canonical NaN）；MHA 模块为 4（rta_asm：最近舍入、平局远离零，判断 NaN）；libmha_bwd 为 0（standard） |
| 截断 | 只用于 attention kernel 的 MFMA 操作数打包（fmha_bwd_gfx942、fmha_gfx1201、hstu）和 gdr_prefill，GEMM 输出不用 |

aiter 自己的 gfx942 FlyDSL blockscale MoE 已经在 epilogue 用不判断 NaN 的整数 RNE，因此 PR #8765 也改用整数 RNE（本地 commit 85a479be9），FP16 仍用硬件转换。kernel 注释写明了 NaN 的行为（可能变成 ±Inf 或 ±0）。改完后 `exact` 的 28 项与改之前逐位相同（数据中没有 NaN）。

**更小的 tile：256×128（pyhip pf1 的 `tile_n=128`）与 128×256（`tile_m=128`）**

256×128 的做法：
- B tile 改为 2 个 packet（16 KiB），LDS 共 48 KiB；
- 每个 wave 负责 32 列，只有一个 128 列的 side，每个 K 块只有一个 B scale；
- epilogue 中一行是 256 B，每条 `buffer_store_dwordx4` 写 4 行；
- 输出与 256×256 逐位相同：两种 B 布局、两种 epilogue、M / N 尾块都测过（单测 96 + 2 项）。

第一版沿用每个 K 块 4 个 stage，每个 stage 算一个 A packet：
- 每个 compute 阶段每个 wave 只有 16 条 MFMA（256 周期），盖不住另一组 wave 的访存阶段（LDS 读写和 barrier）；
- 主循环 MFMA 效率只有 73–75%，256×256 是 94%。

第二版改为每个 K 块 2 个 stage，每个 stage 算 2 个 A packet：
- compute 阶段恢复为 32 条 MFMA，主循环效率提高到 82–83%；
- 剩下的损失主要来自 LDS 带宽。每个 K 块一个 WG 经过 LDS 的数据是 208 KiB（4 个 wave_n 各读一遍 A），按 128 B/周期要 1664 周期，而每个 SIMD 的 MFMA 只有 2048 周期，占 81%。256×256 是 256 KiB 对 4096 周期，占 50%。

结果用 `tile_bench.py` 测：CUDA graph，randn/4，preshuffled B，小 tile 用 early_barrier = 1，三种 tile 交替测 3 轮，各取最快。表中是 256×256 时间 / 小 tile 时间（256×128 / 128×256），> 1 表示小 tile 更快；括号内是 256×256 的轮数（小 tile 的轮数约为 2 倍，N = 576 / 1152 时 256×128 少一些）。另一个租户也在用这些 GPU，单次结果有噪声：

| GEMM（N × K） | M = 4096 | M = 8192 | M = 16384 | M = 32768 |
|---|---|---|---|---|
| wqkv_a 1792 × 5120 | 1.28 / **1.36**（0.37） | 0.84 / 0.87（0.74） | 1.05 / **1.09**（1.47） | 0.88 / 0.92（2.95） |
| wq_b 8192 × 1280 | 0.89 / 0.91（1.68） | 1.00 / 1.02（3.37） | 0.90 / 0.92（6.74） | 0.91 / 0.93（13.47） |
| wo_b 5120 × 2048 | 1.06 / **1.09**（1.05） | 1.01 / 1.04（2.11） | 0.93 / 0.95（4.21） | 0.90 / 0.93（8.42） |
| indexer.wq_b 4096 × 1280 | 0.94 / 0.94（0.84） | 0.90 / 0.91（1.68） | 0.97 / 0.99（3.37） | 0.90 / 0.92（6.74） |
| wo_b 5120 × 1024 | 1.05 / 1.07（1.05） | 1.01 / 1.03（2.11） | 0.96 / 0.99（4.21） | 0.90 / 0.95（8.42） |
| shared gate‖up 576 × 5120（TP8） | 1.60 / **1.68**（0.16） | **1.38** / 0.86（0.32） | 0.79 / 0.84（0.63） | 1.04 / 1.39（1.26） |
| shared gate‖up 1152 × 5120（TP4） | 1.35 / **1.39**（0.26） | **1.22** / 0.92（0.53） | **1.39** / 1.14（1.05） | 1.11 / 1.06（2.11） |
| shared down 5120 × 640 | 1.04 / 1.04（1.05） | 1.04 / 1.03（2.11） | 0.95 / 0.97（4.21） | 0.91 / 0.92（8.42） |
| engram 25600 × 6144 | 0.89 / 0.93（5.26） | 0.85 / 0.94（10.53） | 0.82 / 0.87（21.05） | 0.83 / 0.79（42.11） |

每个数字和 µs 见 `pr8765_tiles.txt`（未保留）。

**128×256 tile（pyhip pf1 的 `tile_m=128`）**

做法：
- A tile 只有 2 个 packet。每个 K 块 2 个 stage，每个 stage 算一个 A packet 对两个 128 列的 B side，compute 阶段同样是每个 wave 32 条 MFMA；
- 4 个 B packet 在 stage 0 一起加载（4 个 VGPR 槽），stage 1 写入 LDS；A1 在 stage 0 写入，A0 在 stage 1 写入；
- lds.a 仍是 32 KiB：epilogue 要经 lds.a 和 lds.b 暂存 128 行 × 256 列（64 KiB）；
- 每个 K 块经过 LDS 的数据是 176 KiB，按 128 B/周期要 1408 周期，占 2048 周期 MFMA 的 69%（256×128 为 81%）；
- 主循环 MFMA 效率 87–88%（M = 16384，kernel 内时间戳），256×128 为 82–83%，256×256 为 94%；
- 输出与 256×256 逐位相同（pyhip 单测共 146 项）。

结论：
- 128×256 在多数形状上比 256×128 快 1–6%，因为 LDS 流量更少。N = 576 / 1152 时 256×128 不用补齐 N，轮数更少（N = 1152、M = 16384：1.89 vs 2.11 轮），这时 256×128 更快；
- wqkv_a 在 M = 16384 时，128×256 快 8.8%，256×128 快 5.0%。尾轮虽然消除了，但两方面抵消了收益：
  - 小 tile 每个 tile 的耗时约为 256×256 的 0.6 倍，而不是 0.5 倍；
  - 256×256 的第二轮只有一半 CU 在算，功耗低、时钟高（主循环 1.18 GHz，256×128 为 1.01 GHz），本身已补回一部分尾轮损失；
- 大形状（M ≥ 16384，wqkv_a 和 shared gate‖up 除外）上 256×256 最快：128×256 为 0.79–0.99 倍（多数在 0.92 以上），256×128 为 0.82–0.97 倍；
- 收益最大的是 N = 576 / 1152 的 shared expert，以及 M ≤ 4096 时 N 小的形状。这些情况下 256×256 只用到少数 CU；
- 没有一种 tile 在所有形状上都最快，所以两种都交给 tuner 按形状选；
- 要进一步提高小 tile 的效率需要减少 LDS 流量，例如改用 32x32x16 的 MFMA，每次乘加需要的操作数字节减半。

**移植到 PR #8765，作为 tuner 候选**（commit 1d04410f2）

kernel：
- `compile_gemm_fp8_blockscale_gfx942(TILE_M, TILE_N, ...)` 接受 (256, 256)、(128, 256)、(256, 128)，流水线与 pyhip 相同；
- compute 阶段拆成半阶段（一个 A packet × 一个 128 列的 B half），按 C 的顺序执行，所以 FIFO 的 retire 和最后的 drain 对三种 tile 都不用改；
- 256×256 的输出与改动前逐位相同。

tuner 与调用：
- `kernelInstance` 增加 `tile_m` / `tile_n`（默认 256×256）。kernelId 4 / 5 是 128×256（plain / preshuffled B），6 / 7 是 256×128，追加在后面，已有 tuned 表里的 ID 不变；
- `kernel_fits_shape` 按 tile 检查 i32 范围，adapter 按 kernelName 编译对应的 tile；
- PR 单测 `op_tests/test_gemm_a8w8_blockscale.py` 对每个 gfx942 tile 都跑一遍，README 的 kernelId 表也已更新。

精度：
- `pr8765_regression.py exact --tile`（7 个带尾块的形状 × 2 种 B 布局 × BF16 / FP16）：BF16 与 256×256 逐位相同，C 之后的保护区没有被写，C 的每个元素都写到了；
- FP16 最多差 1 ulp。LLVM 把 FIFO drain 的 FMA 与 FP16 转换融合成 `v_fma_mixlo_f16` / `v_fma_mixhi_f16`（每个 lane 8 个值），只舍入一次；其余元素先舍入到 FP32 再转换。被 drain 的 C 元素随 tile 不同，所以只在 FP16 舍入中点附近不同，例如 4097 × 4096 × 512 上 16.8M 个元素中有 65 个（128×256）。256×256 本身也有这种融合；
- PR 单测 112 行：三种 tile 的 err 都等于 CK 的 err（最大 5.9e-6）。

性能（`pr8765_regression.py perf --tile`，run_perftest + tuner 数据，256×256 时间 / 小 tile 时间）：
- wqkv_a：M = 4096 为 1.33 / 1.23（128×256 / 256×128），M = 16384 为 1.05 / 0.97；
- M = 4096 时 wo_b 5120 × 2048 为 1.12 / 1.08，wo_b 5120 × 1024 为 1.09 / 1.05，shared down 为 1.05 / 0.88；
- 其余形状和 PR 的 headline 形状上 256×256 更快（小 tile 为 0.68–0.98）。

FlyDSL-only tuner 的演示（`--libtype flydsl --preshuffle`，V4.1 每 rank 的 6 组 (N, K) × M = 1024 / 4096 / 16384，结果只写到 /tmp，没有改 aiter 的 tuned 表）：

| N × K | M = 1024 | M = 4096 | M = 16384 |
|---|---|---|---|
| wqkv_a 1792 × 5120 | 128×256，1.71 倍 | 128×256，1.30 倍 | 128×256，1.01 倍 |
| wq_b 8192 × 1280 | 256×128，1.17 倍 | 256×256 | 256×256 |
| wo_b 5120 × 2048 | 128×256，1.39 倍 | 128×256，1.12 倍 | 256×256 |
| indexer.wq_b 4096 × 1280 | 128×256，1.48 倍 | 256×256 | 256×256 |
| wo_b 5120 × 1024 | 128×256，1.29 倍 | 128×256，1.02 倍 | 256×256 |
| shared down 5120 × 640 | 128×256，1.13 倍 | 256×256 | 256×256 |

倍数是相对 256×256。18 个形状中 10 个选了小 tile。PR 单测（uniform 数据，preshuffled B）中，M = 4096 时 wqkv_a 的 CK 是 124.1 µs，256×256 是 120.4 µs，128×256 是 93.1 µs；M = 1000 时 8192 × 1280 和 5120 × 2048 的 128×256 比 CK 快 1.37 / 1.34 倍，wqkv_a 仍是 CK 快。所以重新调表之后，S1 可以在更小的 M 上改用 FlyDSL（目前是 M ≥ 8192）。

**PR #8765 替换的全部 tuned 行：3 个 commit 前后**

测的行：
- PR head d65d54b75 相对它合并的 main 4891e69e1，在 19 张 tuned 表里把 20,912 行换成了 gfx942 FlyDSL kernel（`replaced_rows.py`）；
- 其中 MI300X（cu_num 304）的 20,667 行全部重测：110 组 (N, K, B 布局)，M 为 256–131072。被替换的都是 CK 行，另有 178 行是新加的形状。cu_num 80 的 245 行这台机器测不了。

方法（`pr8765_rows_bench.py`，8 张 GPU 约 64 分钟）：
- base 是 PR head 的 256×256；新的是 1d04410f2 的 256×256、128×256、256×128（这一行 B 布局下的 kernelId 2/4/6 或 3/5/7），像 tuner 一样取最快的；
- 计时同 tuner：`generate_data`（seed 0）、`run_perftest`，4 个 kernel 交替 2 轮，各取最快。plain B 的行也计入 adapter 每次调用的 x_scale 转置。第一轮比最快的新 tile 慢 10% 以上的 tile 不测第二轮；
- 第一轮加速比 < 1 的 49 行，再用 6 轮、不剪枝复测。复测前最低 0.949（qwen3_vl_235b 的 M = 59904–60160、N = K = 4096，相邻三行），复测后最低 0.996（mimo_v2_6 的 65536 × 4096 × 32768），没有慢 1% 以上的行。

结果（PR head 时间 / 新时间，> 1 表示变快）。"256×256" 只用前两个 commit，kernelName 不变，不用改表；"重新调表" 按行选最快的 tile：

| 范围 | 行数 | PR head 总时间 | 256×256：总时间之比 / 几何平均 / 最小–最大 | 重新调表：几何平均 / 最大 | 选小 tile 的行 |
|---|---|---|---|---|---|
| 全部 | 20,667 | 41.07 s | 1.027 / 1.037 / 0.996–1.188 | 1.038 / 1.325 | 534 |
| K ≤ 1024 | 1,831 | 0.84 s | 1.091 / 1.092 / 1.035–1.188 | 1.093 / 1.202 | 37 |
| 1024 < K ≤ 2048 | 2,237 | 1.52 s | 1.061 / 1.061 / 1.012–1.147 | 1.062 / 1.175 | 69 |
| 2048 < K ≤ 4096 | 5,050 | 5.53 s | 1.036 / 1.036 / 1.002–1.110 | 1.037 / 1.174 | 106 |
| 4096 < K ≤ 8192 | 10,280 | 28.05 s | 1.024 / 1.025 / 0.996–1.074 | 1.026 / 1.316 | 293 |
| K > 8192 | 1,269 | 5.13 s | 1.013 / 1.015 / 0.996–1.039 | 1.016 / 1.325 | 29 |

按表（几何平均，括号内为最小–最大或最大）：

| 表 | 行数 | 256×256 | 重新调表 | 选小 tile 的行 |
|---|---|---|---|---|
| qwen36_27b | 8,648 | 1.036（1.000–1.161） | 1.037（1.189） | 194 |
| qwen3_vl_32b | 7,395 | 1.034（0.996–1.150） | 1.035（1.174） | 168 |
| qwen3_vl_235b | 3,443 | 1.044（1.005–1.130） | 1.044（1.171） | 57 |
| glm5_1 | 634 | 1.051（1.004–1.115） | 1.055（1.168） | 75 |
| glm5_3_flash | 192 | 1.039（1.003–1.109） | 1.041（1.123） | 8 |
| bpreshuffle dsv3 | 77 | 1.012（0.997–1.034） | 1.021（1.283） | 6 |
| glm5.2 | 63 | 1.038（1.010–1.132） | 1.038（1.138） | 1 |
| bpreshuffle mimo_v2_6 | 46 | 1.031（1.006–1.102） | 1.033（1.133） | 2 |
| ds_v3 | 34 | 1.053（1.013–1.141） | 1.055（1.141） | 3 |
| gemma4_31b | 30 | 1.020（1.006–1.038） | 1.030（1.131） | 5 |
| glm5 bpreshuffle | 23 | 1.041（1.005–1.102） | 1.066（1.316） | 4 |
| mimo_v2_6 | 17 | 1.032（0.996–1.092） | 1.049（1.325） | 1 |
| qwen3_5_122b_a10b | 14 | 1.061（1.012–1.156） | 1.068（1.202） | 2 |
| qwen38_27b | 13 | 1.025（1.004–1.043） | 1.028（1.073） | 2 |
| qwen3_5_397b_a13b | 12 | 1.064（1.017–1.188） | 1.068（1.188） | 2 |
| dsv4 bpreshuffle | 12 | 1.079（1.017–1.125） | 1.080（1.125） | 1 |
| qwen3_14b | 10 | 1.015（1.002–1.024） | 1.025（1.120） | 2 |
| bpreshuffle qwen3.5_397b | 3 | 1.028（1.011–1.039） | 1.047（1.091） | 1 |
| dsv4 | 1 | 1.095 | 1.095 | 0 |

- 选小 tile 的 534 行中 343 行是 128×256、191 行是 256×128，只有 1 行的 M ≥ 32768；
- 重测的 PR head 时间与表中 PR 行的 us 之比，中位数 0.994（p5 0.962，p95 1.025），测量条件与 PR 调表时一致；
- 相对被替换的 CK 行（表中的 us，20,489 行，不是同一次测的）：PR head 几何平均快 1.26 倍，加上 3 个 commit 为 1.32 倍；
- 每一行的数据见 `pr8765_replaced_rows.csv.gz`；按表、K、M 和 (N, K) 的汇总见 `pr8765_replaced_rows_summary.txt`（均未保留）。

精度没有 regression：
- 20,667 行中，三个 tile 的 BF16 输出都与 PR head 逐位相同，errRatio 都是 0（与表中 PR 行记录的一样），calc_diff ≤ 8.9e-9；
- 在最终的 commit 上重跑 `exact`（old 为 PR head）：三个 tile 各 28 项都通过，256×256 的 FP16 也与 PR head 逐位相同，小 tile 的 FP16 最多差 1 ulp（见上文）；
- PR 单测 112 行：三个 tile 的 err 都等于 CK 的 err（最大 5.9e-6）。

## 6. 为什么不用精确的 S0

S0 保留 32×32 scale，结果逐位精确，但在 gfx942 上需要：

1. 每 32 K（即每条 16x16x32 MFMA）在累加器上乘一次 scale：每条 MFMA 产生每 lane 4 个输出，要配 4 条 FP32 FMA（4×4 = 16 周期，等于 MFMA 本身），即使用 `v_pk_fma_f32` 也要 2 条，VALU 时间约为 MFMA 的 50%。pf1 现在每 128 K 才乘一次，每条 MFMA 配 1 条 FMA（约 25%）。如果激活也是 1×32 MX，scale 是 sa·sw 的外积，还要再加乘法，VALU 接近 MFMA 的 100%；
2. 一条 MFMA 的 32 个 K 必须正好落在一个 group 内。pf1 的 K 映射（`ds_read_b128` 后按 8 字节拆分）让一条 MFMA 覆盖 K {0–7, 16–23, 32–39, 48–55}，横跨两个 group，必须改映射（例如 A 改用 `ds_read_b64`）；
3. 以上都需要一个新 kernel，而它换来的精度提升在第 4 节的数据里看不到（S1 已比激活量化误差小 4 个数量级）。

S5（32×128）是可选的折中：误差约为 S1 的一半，kernel 只需把 ScaleB 改成按 32 行条带取，hot loop 不变。目前没有必要。

## 7. 复现

```bash
# 环境：venv 里的 FlyDSL 太旧，使用独立安装的 0.5.5，并让 pyhip 可导入
pip install --no-deps --target /tmp/flydsl_055 flydsl==0.5.5
mkdir -p /tmp/pyhip_path && ln -sfn $PWD/src /tmp/pyhip_path/pyhip
export PYTHONPATH=/tmp/flydsl_055:/tmp/pyhip_path

# 正确性（--import-mode=importlib：tests/triton 会遮住真正的 triton 包）
python -m pytest -q --import-mode=importlib tests/contrib/gemm/test_mxfp8_gfx942.py \
    tests/contrib/gemm/test_a8w8_blockscale_gfx942_flydsl.py -k "mxfp8 or 2x4-lds-pf1"

# V4.1-Flash 精度研究（按需用 HTTP range 下载单个张量，缓存到 ~/.cache/dsv41_fp8）
cd tests/contrib/gemm/mxfp8_gfx942
python accuracy_dsv41.py 0 1 2 5 10 19 20 30 39 [--outliers]

# 性能与 hot-loop MFMA 效率
python bench_mxfp8_gfx942.py --early 0 1 [--tokens 8192] [形状名 ...]

# 5.6 节：ATT（decoder 解压到 $DEC，见 att_analyze.py）、kernel 内时间戳与 epilogue 实验（需要 sglang 环境）
cd att && source ../sglang/env.sh
rocprofv3 --att --att-library-path $DEC/opt/rocm/lib --kernel-include-regex gemm_a8w8_blockscale_8wave \
    --kernel-iteration-range "[199]" -d /tmp/att_wqb -- python att_driver.py 8192 1280 16384 200
python att_analyze.py /tmp/att_wqb/ui_output_agent_*_dispatch_* 1280
python probe_bench.py && python coalesced_bench.py && python store_aux_bench.py
python tile_bench.py --m 4096 8192 16384 32768 --early 1 --passes 3   # 256×256 / 256×128 / 128×256

# 5.6 节：PR #8765 的回归（/tmp/aiter_pr8765 分支 gfx942-blockscale-epilogue-tiles 上的 3 个本地 commit）
cd ../pr8765
git -C /tmp/aiter_pr8765 show d65d54b75:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave_gfx942.py > /tmp/pr8765_head.py
python pr8765_regression.py exact --old /tmp/pr8765_head.py
python pr8765_regression.py perf --old /tmp/pr8765_head.py --out /tmp/pr8765_perf.json
#   新 tile 与 256×256 对比（old 取当前 commit 的 kernel，--tile 只改 new 的 tile）
git -C /tmp/aiter_pr8765 show HEAD:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave_gfx942.py > /tmp/pr8765_tip.py
python pr8765_regression.py exact --old /tmp/pr8765_tip.py --tile 128x256        # 以及 256x128
python pr8765_regression.py perf --old /tmp/pr8765_tip.py --tile 128x256 --no-tables --out /tmp/tile.json
#   整数 RNE 的实验 kernel：在合并写的 kernel 副本上打 aiter_pr8765_bf16_integer_rne.patch，存为 /tmp/pr8765_rne.py
python epilogue_variants.py /tmp/pr8765_head.py /tmp/pr8765_rne.py
python bf16_rounding_check.py                                     # 截断 / 整数 RNE / LLVM RNE 的精度与 NaN
(cd /tmp/aiter_pr8765 && python op_tests/test_gemm_a8w8_blockscale.py -m 1 33 256 1000 4096 8192 16384 \
    -nk 24576,1536 1792,5120 8192,1280 5120,2048 --ck_preshuffle True False --table)
#   FlyDSL-only tuner（V4.1 每 rank 的 18 个形状；-o 写到 /tmp，不改 aiter 的 tuned 表）
(cd /tmp/aiter_pr8765 && python csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py \
    -i $PYHIP/tests/contrib/gemm/mxfp8_gfx942/pr8765/v41_untuned.csv \
    -o /tmp/v41_tuned.csv -o2 /tmp/v41_profile.csv --libtype flydsl --preshuffle --mp 2 --shape_grouped)
#   PR #8765 替换的全部 tuned 行：PR head vs 3 个 commit（每张 GPU 一个分片）
(cd /tmp/aiter_pr8765 && python3 $PYHIP/tests/contrib/gemm/mxfp8_gfx942/pr8765/replaced_rows.py --out /tmp/rows.json)
for i in 0 1 2 3 4 5 6 7; do HIP_VISIBLE_DEVICES=$i python pr8765_rows_bench.py --rows /tmp/rows.json \
    --old /tmp/pr8765_head.py --shard $i --nshards 8 --out /tmp/rows_$i.jsonl & done; wait
python pr8765_rows_summary.py /tmp/rows_*.jsonl --csv /tmp/rows.csv
```

## 8. 风险与后续

- GSM8K 已在全模型上确认（第 9 节）；更长上下文和其他任务（MMLU、长文本）还没测；
- 激活量化应与 RMSNorm（或 SiLU·mul）融合，避免单独一次 HBM 往返。M = 16384、K = 5120 时它要 67 µs，占 wqkv_a 的 17%、TP8 shared gate‖up 的 32%（9.5.4 节）；
- 小 N 形状的占用率（5.5 节）。pf1 在补齐后 K < 512（少于 4 个 K 块）时比 CK 慢约 2 倍，TP8 的 shared down 因此改走 CK；这一点可以在 PR #8765 中修；
- pf1 的 epilogue 与尾轮（5.6 节）：
  - PR #8765 之上的 3 个 commit（/tmp/aiter_pr8765 分支 gfx942-blockscale-epilogue-tiles，已推到 fork 的 luwei/gfx942-blockscale-gemm-further-opt，还没有进 PR #8765）：895d0d7f3 经 LDS 合并写 C；85a479be9 BF16 整数 RNE；1d04410f2 128×256 / 256×128 tile 作为 tuner 候选（kernelId 4–7）。PR #8765 替换的 20,667 行 MI300X tuned 行全部重测过，没有性能和精度 regression（5.6 节最后）；
  - 整数 RNE 跟随 aiter main 的先例（gfx942 FlyDSL MoE blockscale 的 `pack_bf16x2_rne` 等）。代价是 FP32 scale 为 0x7FFFFFFF / 0xFFFFFFFF 这类 NaN 时输出会变成 ±0，而不是 NaN。如果 reviewer 要求保留 NaN，就回到 `acc.to(BFloat16)`，只损失 1–4%；pyhip pf1 的 `rne=True` 也是同样的行为；
  - 新 tile 推到 PR 之后，用 tuner 重新调 V4.1 的形状，并降低 S1 用 FlyDSL 的 M 阈值（M = 4096 时 wqkv_a 的 128×256 已比 CK 快 1.33 倍）；
  - 更进一步：让写 C 与下一个 tile 的 MFMA 重叠（persistent kernel），对 wqkv_a 的最后一轮做 stream-K，或者用 32x32x16 的 MFMA 减少 LDS 流量；
- S1 小 M 时走的 aiter CK blockscale 没有这些形状的调优配置（日志中有 "not found tuned config"）。M ≤ 256 时它比 BF16 展开慢 1.1–4.3 倍（engram.wkv 除外），K = 5120 的形状在 M ≤ 64 时还比调优后的 Triton（split-K）慢，影响 decode（9.5.2 节）。应该先用 aiter 的 tuner 调这些形状；
- routed expert 的 FP4 权重不在本文范围，可参考 fd2；
- `early_barrier` 可以回推到 aiter PR #8765（`rne` 已在本地 commit 85a479be9 中）；
- 9.4 节的 indexer launcher 修复应回推到 aiter PR #7017；9.2 节中 Triton 基线的 gfx942 修复、量化 kernel 和 split-K 改动可以单独给 upstream sglang 提 PR。

## 9. sglang 集成、V4.1-Flash 全模型 GSM8K 与性能

### 9.1 运行环境

- 本地 `/sgl-workspace/sglang`（2026-05）还不支持 V4.1（`DeepseekV41ForCausalLM` 2026-09 才进 upstream），所以用 upstream main `f78d9ce123`（2026-12-15）的独立 worktree。新依赖装在独立目录，用 `PYTHONPATH` 叠加，没有改 `/opt/venv` 和 `/sgl-workspace`（[env.sh](scripts/sglang/env.sh)）。
- aiter：PR #8765 head（`d65d54b75`，包含 gfx942 FlyDSL pf1 blockscale，FlyDSL 0.5.5），加上 PR #7017 的 gfx942 FP4 indexer kernel。upstream sglang 在 gfx942 上跑 V4.1 的 indexer 需要它，aiter main 里还没有。
- 模型：HF `deepseek-ai/DeepSeek-V4.1-Flash`（510 GB），放在 `/dev/shm`。
- GSM8K 和 9.4 节的结果用 GPU 4–7、TP4 + EP4（当时 GPU 0–3 上有其他用户的任务）；9.5 节的 TP8 + EP8 用 GPU 0–7（当时空闲）。必须开 EP：routed expert 加载时由 FP4 转成 FP8 128×128，要求每个 rank 的 K 是 128 的倍数，而 TP4 不开 EP 时 w2 的 K = 576。
- 启动脚本 [launch_v41.sh](scripts/sglang/launch_v41.sh)。除 recipe 的常规参数外，有几项是这台机器需要的：`SGLANG_DSV4_FP4_DEQUANT=1`（gfx942 没有 FP4 MFMA）；`SGLANG_HACK_FLASHMLA_BACKEND=triton`（本机的 tilelang 0.1.7 编译不了 upstream 的 tilelang FP8 attention）；`--image-processor-backend pil`（V4.1 的 Rust 图像预处理扩展编译会卡住）；`--engram-config '{"placement": "cpu"}'`（约 200 GB 的 engram 表放主机内存）。

三种配置只在 dense FP8 linear 上不同，MoE、attention、indexer、engram 完全一样：

| 配置 | 开关 | dense FP8 linear |
|---|---|---|
| **S1 + PR #8765**（本方案） | 默认，gfx942 上自动启用 | 加载时 32×32 → 128×128 FNUZ（S1）；激活 1×128、FP32 scale（A1）；M ≥ 8192 用 PR #8765 FlyDSL pf1，M < 8192 用 aiter CK bpreshuffle |
| 之前的 MXFP8（Triton） | `SGLANG_GFX942_MXFP8_BLOCK128=0 --fp8-gemm-backend triton` | 权重保持 32×32（FNUZ，scale ×2）；激活 1×32 UE8M0（FNUZ 上限 224）；Triton `_w8a8_block_fp8_matmul` |
| BF16 展开（upstream 当前 gfx942 默认） | `SGLANG_GFX942_MXFP8_BLOCK128=0` | 权重反量化成 BF16，激活不量化，hipBLASLt |

### 9.2 sglang 改动

补丁 `sglang/sglang_gfx942_mxfp8_block128.patch`，基于 upstream main `f78d9ce123`：

| 文件 | 改动 |
|---|---|
| `srt/layers/quantization/mxfp8_block128_gfx942.py`（新） | 平台判断、S1 转换、GEMM 入口 |
| `srt/layers/quantization/fp8.py` | `Fp8LinearMethod` 三处挂钩：`__init__` 判断是否启用；`process_weights_after_loading_block_quant` 转换后直接返回，不再走 FNUZ 归一化和 BF16 展开；`apply` 转到新的 linear |
| `srt/environ.py` | `SGLANG_GFX942_MXFP8_BLOCK128`（默认 1）、`SGLANG_GFX942_MXFP8_BLOCK128_FLYDSL_MIN_M`（默认 8192） |
| `kernels/ops/quantization/fp8_kernel.py` | 只影响 Triton 基线。upstream 的 1×32 UE8M0 激活量化在 ROCm 上会调用只有 CUDA 才有的 JIT kernel（`NameError`）。ROCm 改走新的 Triton kernel `_per_token_group_quant_8bit_tiles`：每个 program 处理 4–8 行 × 256–1024 列（多个 group），输出与逐 group 的 kernel 逐位相同；16384×5120 从 1300 µs 降到 67 µs（3.9 TB/s） |
| `kernels/ops/gemm/fp8_kernel.py` | 只影响 Triton 基线。AMD Triton 编译 M = 1 特化的 `_w8a8_block_fp8_matmul` 时断言失败，改为不按 M 特化。ROCm 上也允许调优配置选用 split-K / swap-AB kernel（原来只在 sm90 上可用）。split-K 归约 kernel 的元素个数不再是 constexpr，否则每个新的 M 都要重新编译 |
| `kernels/ops/gemm/configs/N=…,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[32, 32].json`（新，10 个） | V4.1 在 TP4 / TP8 下每 rank 形状的 Triton 调优配置（9.5.1 节） |
| `test/registered/unit/layers/quantization/test_mxfp8_block128_gfx942.py`（新） | 6 个单测：误差界；δ = 0 的块逐字节不变；NaN 与非 2 的幂 scale 报错；两条 GEMM 路径与参考一致；开关关闭时不转换；Triton 基线（1×32 量化逐位对照，split-K GEMM 精度） |

启用条件（全部满足才转换）：ROCm 且是 gfx942（不是 gfx95x）；`weight_block_size == [32, 32]` 且 `scale_fmt == "ue8m0"`；开关打开；fp8 gemm backend 不是显式指定的 `triton`；aiter 中有 PR #8765 的 gfx942 kernel；N % 16 == 0；该层没有 `keep_plain_weight_layout`。

转换在 `process_weights_after_loading` 阶段逐层进行，结果与 pyhip 的 `convert_mx_fp8_weight` 在 V4.1 真实权重上逐字节相同，之后做 `shuffle_weight(16, 16)`。K 不是 128 的倍数时补零到 128 的倍数，运行时激活同样补零（TP4 下 shared expert down 的 K = 576 → 640）。每个 rank 转换的形状：

| 层 | TP4 + EP4，N × K | TP8 + EP8，N × K |
|---|---|---|
| attn.wqkv_a（wq_a‖wkv，upstream 已合并） | 1792 × 5120 | 1792 × 5120 |
| attn.wq_b | 8192 × 1280 | 4096 × 1280 |
| attn.wo_b | 5120 × 2048 | 5120 × 1024 |
| shared expert gate‖up / down | 1152 × 5120 / 5120 × 576（补到 640） | 576 × 5120 / 5120 × 288（补到 384） |
| indexer.wq_b | 4096 × 1280 | 4096 × 1280 |
| engram.wkv | 25600 × 6144 | 25600 × 6144 |

不转换的层：wo_a 在 gfx942 上 upstream 本来就是 BF16；routed expert 是 FP4。两者在三种配置中相同。

GEMM：激活用 aiter `per_1x128` 量化（`transpose_scale=True`，scale 在内存中就是 kernel 要的 `[K/128, M]`）。M ≥ 8192 且补齐后的 K ≥ 512 时走 PR #8765 的 `run_gemm_a8w8_blockscale`（kernel 名 `gemm_a8w8_blockscale_8wave_gfx942_ps1`），其余走 aiter `gemm_a8w8_blockscale_bpreshuffle`，使用同一份权重、激活和 scale，在测过的 5 个形状 × 11 个 M 上输出与 FlyDSL 逐位相同。分两条路径是因为每 rank 的 N 只有 1152–8192，256×256 tile 在小 M 时只占少数 CU（M = 1 时 wqkv_a 92 µs vs 24 µs）。阈值取自这些形状上测得的交叉点：M = 4096 时 CK 在 5 个形状中的 4 个上更快，M = 8192 时 FlyDSL 快 1.0–1.3 倍。K 的条件是因为 pf1 在 K 块少于 4 个时明显变慢。M = 16384、N = 5120 时：K = 256、384、512 分别为 199、361、157 µs，CK 为 116、160、188 µs，输出都逐位相同。这一条只影响 TP8 的 shared down（K = 288 → 384）。

### 9.3 GSM8K

方法：使用 sglang `few_shot_gsm8k` 的 prompt（8-shot completion，不走 chat template），greedy，`max_new_tokens 512`，全部 1319 题，256 并发。[gsm8k_eval.py](scripts/sglang/gsm8k_eval.py) 保存每题的输出。

同一配置重复运行，结果也不相同：dsv4 后端的输出随 batch 组成变化（upstream 文档说明它不保证逐位确定），两次运行之间约 12% 的题目对错翻转，单次准确率有约 ±1 个点的波动。所以每种配置跑 7–8 次取平均：

| 配置 | 次数 | 平均 | 标准差 | 范围 |
|---|---|---|---|---|
| **S1 + PR #8765** | 8 | **86.43%** | 0.80 | 84.76–87.34 |
| 之前的 MXFP8（Triton） | 8 | 86.37% | 0.57 | 85.22–87.04 |
| BF16 展开 | 7 | 86.31% | 0.86 | 85.52–87.64 |

- S1 − Triton = +0.06 点，95% 置信区间 [−0.62, +0.74]；S1 − BF16 展开 = +0.12 点，[−0.73, +0.96]。三者之间没有可测的差别。
- 这与第 4 节一致：A1×S1 的 GEMM 误差不高于原生 1×32 MX（A3）。连激活不量化的 BF16 展开也看不出差别，说明在 GSM8K 上 dense FP8 GEMM 不是精度瓶颈。
- 绝对值（约 86.4%）低于 upstream 在 MI35x 上的 91.1%（TP4，FP4 expert 原生计算，DSpark）。差别来自其他部分（FP4 expert 转 FP8 后 MoE 激活按 1×128 量化、Triton decode attention、未合入的 gfx942 indexer kernel 等）。这些在三种配置中相同，与本方案无关。

每次运行的结果见 `sglang/gsm8k_runs.json`（未保留），汇总脚本 [aggregate_gsm8k.py](scripts/sglang/aggregate_gsm8k.py)。

### 9.4 性能（8K prefill、TP4、Triton 调优前）

本节是 Triton 基线调优前的结果（默认配置、逐 group 的激活量化）。调优后的 Triton、TP8 和 16K prefill 见 9.5 节。

**dense GEMM 单次调用**：含激活量化，CUDA graph 回放，GPU 7，TP4 每 rank 的形状。三个值依次对应 M = 1 / 512 / 8192，单位 µs（[bench_linears.py](scripts/sglang/bench_linears.py) `--tp 4 --ms 1 512 8192`，configs 目录中没有 32×32 的 JSON 时）：

| GEMM（N × K） | Triton 32×32（调优前） | S1 + PR #8765 | BF16 展开 |
|---|---|---|---|
| wqkv_a 1792 × 5120 | 78.6 / 197.9 / 2207.7 | 24.7 / 33.4 / 199.9 | 8.2 / 32.0 / 236.6 |
| wq_b 8192 × 1280 | 25.4 / 131.9 / 1906.2 | 9.3 / 27.9 / 247.4 | 5.6 / 25.9 / 314.1 |
| wo_b 5120 × 2048 | 36.6 / 160.6 / 2102.3 | 12.1 / 31.6 / 255.2 | 8.1 / 28.0 / 298.8 |
| shared gate‖up 1152 × 5120 | 78.9 / 147.1 / 1682.5 | 23.2 / 30.2 / 173.1 | 7.0 / 23.0 / 165.2 |
| shared down 5120 × 576 | 15.9 / 46.3 / 547.6 | 11.1 / 18.3 / 122.2 | 5.2 / 13.4 / 105.6 |

M = 8192 时，S1 比 Triton 快 4.5–11 倍；wqkv_a、wq_b、wo_b 上比 BF16 展开快 1.2–1.3 倍，shared expert 上略慢。M 很小时 BF16 展开最快：S1 小 M 时走的 aiter CK blockscale 对这些形状没有调优配置，激活量化本身只要约 2 µs（9.5.2 节）。

**端到端 prefill**：32 条 8192 token 的随机 prompt，每条只生成 1 个 token（[bench_prefill.py](scripts/sglang/bench_prefill.py)）。另外用 torch profiler 记录 TP0 上一个 8192 token 的 prefill step（[profile_prefill.py](scripts/sglang/profile_prefill.py)）：

| 配置 | prefill 吞吐 | step 墙钟 | GPU 忙 | dense GEMM | dense 激活量化 |
|---|---|---|---|---|---|
| Triton 32×32（调优前） | 16.1–16.4k tok/s | 521 ms | 500 ms | 194.8 ms | 40.9 ms |
| **S1 + PR #8765** | **27.9–28.6k tok/s** | **308 ms** | 289 ms | 26.0 ms（FlyDSL 24.4 + CK 1.6） | 2.7 ms |
| BF16 展开 | 27.2–28.0k tok/s | 314 ms | 292 ms | 约 36.5 ms（hipBLASLt） | 0 |

- dense GEMM 加激活量化从 236 ms 降到 29 ms（约 8 倍），prefill 吞吐是 Triton 的 1.75 倍，与 BF16 展开相当或略好；
- 显存：S1 每 GPU 权重 137.4 GB，BF16 展开 142.5 GB（它同时保留 FP8 和 BF16 两份）；
- GSM8K 一次运行的墙钟（以 decode 为主）：S1 83–93 s，Triton 98–115 s，BF16 展开 81–85 s。

**indexer launcher 修复**：这个问题与本方案无关，但决定了端到端数字。PR #7017 的两个 gfx942 indexer launcher 直接调用 `@flyc.jit` 函数，而 FlyDSL 0.5.5 对普通 JIT 调用每次都会重新 trace（"Every ordinary JIT/compile request traces before ANY artifact hit"），每次 100–176 ms。一个 prefill step 里有 8 个 indexer 层，合计约 1.1 s，GPU 只有约 20% 的时间在计算，三种配置的 prefill 吞吐都只有约 5.4k tok/s，看不出差别。改用 aiter 的 `_run_compiled`（与已合入 aiter 的 gfx950 版本调用方式相同）后，prefill step 变成 GPU-bound，op 测试仍全部通过。上表都是修复后的数字。修复前跑的 GSM8K 只在 host 端不同，kernel 和数值完全相同，已一并计入 9.3 节。补丁见 `sglang/aiter_pr7017_gfx942_launch_cached.patch`。

### 9.5 Triton 调优、TP4 / TP8 与 16K prefill

#### 9.5.1 Triton 基线调优

9.4 节的 Triton 基线没有 `block_shape=[32, 32]` 的 MI300X 配置，用的是默认配置（BLOCK 64×32×32），激活量化的每个 program 也只处理一个 32 元素的 group。为了和"最好的 Triton 版本"比较，做了三处改动（9.2 节）：

1. 调 `_w8a8_block_fp8_matmul` 的配置（[tune_triton_block32.py](scripts/sglang/tune_triton_block32.py)）：覆盖 TP4 / TP8 的 10 个每 rank 形状 × 14 个 M（1–16384），用 CUDA graph 计时，4 张 GPU 约 20 分钟。
   - 第一轮扫 tile：BLOCK_M 16–256、BLOCK_N 16–256、warps、GROUP_M。M ≤ 512 时同时扫 split-K（2–32 路）和 swap-AB。
   - 第二轮在最好的 4 个 tile 上扫 AMD 参数：num_stages 1–3、waves_per_eu 0–2、matrix_instr_nonkdim 16/32、kpack 1/2。最后再扫 GROUP_M。
   - 每个（形状, M）试 180–300 个配置。选出的配置相对 fp32 参考的误差都是 1.7e-3。
   - BLOCK_SIZE_K 只能取 32：这个 kernel 每个 K tile 只读一次 scale，K tile 不能跨过 32 元素的 group。
2. ROCm 上允许调优配置选用 sglang 已有的 split-K / swap-AB kernel。原来它只在 sm90 上启用；小 M 时 grid 太小，split-K 是主要收益来源。
3. 1×32 UE8M0 激活量化改为每个 program 处理多行、多个 group。

GEMM 本身的耗时，默认配置 → 调优后，单位 µs（全部结果见 `sglang/triton_block32_tuning.jsonl`（未保留））：

| N × K | M = 1 | M = 64 | M = 1024 | M = 16384 |
|---|---|---|---|---|
| 1792 × 5120 | 74.6 → 7.4 | 89.7 → 15.0 | 230 → 138 | 3325 → 958 |
| 8192 × 1280 | 21.7 → 7.6 | 22.5 → 13.1 | 246 → 73 | 3620 → 1104 |
| 5120 × 2048 | 33.6 → 7.9 | 38.6 → 16.6 | 274 → 100 | 3881 → 1192 |
| 1152 × 5120 | 74.9 → 6.8 | 88.6 → 12.4 | 165 → 103 | 2146 → 695 |
| 576 × 5120 | 74.3 → 6.0 | 88.4 → 9.8 | 98 → 73 | 1119 → 372 |
| 25600 × 6144 | 179.5 → 60.9 | 273.4 → 115.9 | 3700 → 1291 | 56022 → 18680 |

- M = 16384 时快 3.0–3.5 倍，但也只有 260–325 TFLOPS。原因是每 32 个 K 都要在累加器上做一次 scale 乘加（第 6 节 S0 的问题），而且一次循环只发一个 K 步的 MFMA。
- M ≤ 64 时主要靠 split-K（最多 32 路），快 1.7–12.5 倍。
- 激活量化（16384 × 5120）从 1300 µs 降到 67 µs，输出逐位相同（[bench_quant32.py](scripts/sglang/bench_quant32.py)）。
- 端到端：TP4、32 × 8192 token、chunk 8192，与 9.4 节设置相同，从 16.2k 提到 **25.1k tok/s**（3 次：25.2k、25.0k、25.0k）。GSM8K 跑了一次，86.20%，在 9.3 节 Triton 的范围内，用时 97.5 s。

#### 9.5.2 GEMM 级对比（TP4 / TP8 每 rank 的形状）

单次调用的耗时，单位 µs。含激活量化（BF16 展开不需要量化），CUDA graph，GPU 7。每格依次为 Triton（调优后）/ S1 + PR #8765 / BF16 展开（[bench_linears.py](scripts/sglang/bench_linears.py) `--tp 4 8 --split`，原始数据含 FlyDSL / CK / 量化的分项：`sglang/bench_linears_tp4_tp8.json`（未保留））：

| GEMM（N × K） | M = 1 | M = 64 | M = 1024 | M = 16384 |
|---|---|---|---|---|
| **TP4、TP8 相同** | | | | |
| wqkv_a 1792 × 5120 | 9.7 / 24.4 / 8.0 | 20.7 / 21.3 / 10.0 | 146.0 / 48.9 / 48.1 | 1034 / 411 / 470 |
| indexer.wq_b 4096 × 1280（TP8 的 wq_b 同形状） | 8.9 / 9.5 / 5.8 | 15.1 / 9.1 / 6.6 | 52.7 / 28.5 / 25.2 | 558 / 250 / 317 |
| engram.wkv 25600 × 6144 | 64.6 / 45.0 / 109.0 | 122.9 / 51.5 / 102.1 | 1281 / 497 / 570 | 18273 / 4876 / 8982 |
| **TP4** | | | | |
| wq_b 8192 × 1280 | 10.0 / 9.6 / 5.6 | 16.4 / 9.5 / 8.0 | 92.0 / 48.4 / 46.8 | 1085 / 443 / 631 |
| wo_b 5120 × 2048 | 10.7 / 12.5 / 8.0 | 20.1 / 11.9 / 9.6 | 114.7 / 51.6 / 47.3 | 1240 / 441 / 573 |
| shared gate‖up 1152 × 5120 | 9.2 / 23.8 / 7.1 | 17.6 / 21.5 / 8.0 | 111.7 / 36.6 / 37.7 | 756 / 370 / 343 |
| shared down 5120 × 576 | 8.0 / 10.4 / 5.2 | 10.5 / 11.8 / 6.5 | 38.4 / 26.7 / 19.0 | 325 / 202 / 221 |
| **TP8** | | | | |
| wo_b 5120 × 1024 | 8.6 / 8.5 / 4.8 | 13.8 / 8.6 / 6.9 | 68.7 / 28.8 / 25.7 | 638 / 266 / 331 |
| shared gate‖up 576 × 5120 | 8.5 / 23.8 / 6.5 | 15.0 / 21.7 / 7.9 | 92.3 / 33.4 / 23.0 | 440 / 210 / 170 |
| shared down 5120 × 288 | 6.1 / 9.7 / 5.2 | 7.6 / 10.7 / 5.4 | 20.8 / 21.9 / 13.9 | 195 / 175 / 132 |

- M = 16384（prefill）：S1 比调优后的 Triton 快 2.0–3.8 倍，shared down 只快 1.6 倍（TP4）/ 1.1 倍（TP8）。与 BF16 展开相比，attention 相关的 linear 快 1.14–1.42 倍，engram.wkv 快 1.84 倍，shared expert 上是 0.75–1.09 倍。
- M ≤ 64（decode）：除 engram.wkv 外，BF16 展开最快。engram.wkv 的权重最大（FP8 157 MB），读权重是瓶颈，S1 比 BF16 快 2.0–2.4 倍。S1 在 K = 5120 的形状（wqkv_a、shared gate‖up）上要 21–28 µs，比调优后的 Triton 还慢，因为小 M 时走的 aiter CK blockscale 没有这些形状的调优配置（第 8 节）。

#### 9.5.3 端到端 prefill（16K）

32 条 16384 token 的随机 prompt，每条生成 1 个 token，`--chunked-prefill-size 16384`。这样每个 prefill step 正好是一条 prompt，dense GEMM 的 M = 16384。每种配置跑 3 次，随机种子不同。

另外用 torch profiler 记录 TP0 上一个 16384 token 的 step，按类别汇总 GPU kernel 时间（[trace_summary.py](scripts/sglang/trace_summary.py)，原始数据 `sglang/prefill_16k.json`（未保留））。时间单位为 ms：

| | TP4 S1 | TP4 BF16 展开 | TP4 Triton（调优后） | TP8 S1 | TP8 BF16 展开 | TP8 Triton（调优后） |
|---|---|---|---|---|---|---|
| prefill 吞吐（tok/s，3 次平均） | **30.2k** | 29.7k | 26.9k | **34.5k** | 33.8k | 31.1k |
| 相对 S1 | — | −1.7% | −11.1% | — | −2.0% | −9.9% |
| step GPU 时间 | 534 | 549 | 605 | 470 | 480 | 529 |
| dense FP8 linear（含激活量化） | **52.2** | 66.2 | 134.7 | **40.8** | 49.2 | 104.2 |
| attention + indexer | 134.8 | 135.4 | 130.0 | 147.9 | 149.0 | 144.7 |
| mHC + norm + elementwise | 114.2 | 114.0 | 113.3 | 114.6 | 113.1 | 111.9 |
| all-reduce | 110.3 | 109.6 | 105.9 | 83.4 | 86.4 | 86.3 |
| routed MoE（三种配置都是 FP8 CK） | 87.5 | 88.5 | 86.2 | 52.9 | 52.0 | 52.0 |
| 其他 GEMM（wo_a BF16、mHC FP32） | 30.4 | 30.4 | 30.3 | 25.7 | 25.5 | 25.2 |
| 其他 | 5.0 | 5.0 | 5.0 | 4.3 | 4.3 | 4.4 |

- 三种配置只有 dense FP8 linear 一行不同，其余各行相差在 6 ms 以内（all-reduce 的时间包含等待其他 rank，略有波动）。吞吐差别与 dense 一行一致：每个 step，S1 比 BF16 展开少 14 ms（TP4）/ 8 ms（TP8），比 Triton 少 82 / 63 ms。
- TP8 比 TP4 只快 14%（S1），原因有三：
  - mHC 与 norm（约 114 ms）在每个 rank 上重复计算；
  - attention + indexer 不降反升（135 → 148 ms）；
  - dense 中的 wqkv_a、indexer.wq_b、engram.wkv 是复制的，不随 TP 变小。

  随 TP 变小的只有 MoE、all-reduce 和部分 dense GEMM。所以 TP8 下 dense linear 的占比更低：在 BF16 展开中，TP4 为 12.1%，TP8 为 10.3%。

#### 9.5.4 为什么 FP8 blockscale（S1）的 prefill 只比 BF16 展开快约 2%

原因分三层。

**1. 占比小（Amdahl）**

这些 dense linear 在 BF16 展开的 step 中只占 12.1%（TP4）/ 10.3%（TP8）的 GPU 时间。即使 FP8 让它们快 2 倍，step 也只快 6% / 5%。prefill 的大头是 attention + indexer、mHC 与 norm（FP32 的 torch elementwise）、all-reduce 和 routed MoE。这几部分在三种配置中完全相同，routed MoE 在三种配置下都是 FP8。

**2. FP8 相对 BF16 的上限只有约 1.6 倍，不是标称的 2 倍**

MI300X 的标称峰值是 FP8 2615 TFLOPS、BF16 1307 TFLOPS。但两种 GEMM 满载时都顶在 750 W 功耗墙，FP8 的时钟被压得更低。测法：[bench_fp8_vs_bf16_ideal.py](scripts/sglang/bench_fp8_vs_bf16_ideal.py)，GPU 6，每种持续运行 4 s，功耗和时钟取 amd-smi 在运行中途的采样。

| M × N × K | FP8 pf1 GEMM（TFLOPS） | 功耗 / 时钟 | FP8 + 1×128 量化（TFLOPS） | BF16 hipBLASLt（TFLOPS） | 功耗 / 时钟 | FP8 / BF16 |
|---|---|---|---|---|---|---|
| 16384 × 8192 × 8192 | 1064 | 750 W / 1087 MHz | 1002 | 637 | 750 W / 1311 MHz | 1.67（含量化 1.57） |
| 8192 × 8192 × 8192 | 1001 | 751 W / 1231 MHz | 909 | 633 | 750 W / 1222 MHz | 1.58（1.44） |
| 16384 × 8192 × 1280 | 822 | 750 W / 1231 MHz | 746 | 537 | 750 W / 1302 MHz | 1.53（1.39） |
| 16384 × 5120 × 2048 | 830 | 750 W / 1228 MHz | 770 | 576 | 750 W / 1317 MHz | 1.44（1.34） |

**3. 每 rank 的形状更小，而且 FP8 多一次激活量化**

以下是 M = 16384 时 9.5.2 节的数据：

- GEMM 本身，S1 相对 BF16：
  - wqkv_a、wq_b、wo_b、indexer.wq_b 为 1.35–1.48 倍；
  - engram.wkv 为 1.89 倍（最大的形状，接近上表的上限）；
  - shared gate‖up 为 1.15–1.19 倍；
  - shared down 为 1.12 倍（TP4）/ 0.79 倍（TP8）。

  N 小时 256×256 tile 占不满 CU：N = 576 时只有 192 个 tile，304 个 CU 中 37% 空闲，而且 25% 的列是补齐的；N = 1152 时有 320 个 tile，第二轮只有 16 个。K 小（288–1280）时，prologue / epilogue 占比高。逐指令的 ATT 分析见 5.6 节：attention linear 的主要损失是 epilogue 写 C（每个 tile 约 10 µs，不与 MFMA 重叠）和尾轮。
- 激活量化是单独一次 HBM 往返：读 BF16，写 FP8 和 scale。K = 5120 时它要 67 µs，占 wqkv_a 的 17%、TP8 shared gate‖up 的 32%；其他形状只占 2–7%。BF16 展开没有这一步。
- 加上量化后，S1 相对 BF16 的倍数：attention 相关的 linear 为 1.14–1.42 倍，engram 为 1.84 倍，shared expert 为 0.75–1.09 倍。按每个 step 的实际调用加权（9.5.3 节）：TP4 为 66.2 / 52.2 = 1.27 倍，TP8 为 49.2 / 40.8 = 1.21 倍。

**可以改进的地方**

- 激活量化与 RMSNorm / SiLU·mul 融合；
- 给小 N 的 shared expert 用更窄的 tile：pyhip pf1 的 256×128 tile 在 M = 16384 时让 shared gate‖up（TP4，N = 1152）快 1.4 倍（5.6 节），但 TP8 的 N = 576 只有在 M ≤ 8192 时才变快。256×128 和 128×256 已作为 tuner 候选加入 PR #8765（kernelId 4–7，本地 commit）；
- 修复 pf1 在 K 块少于 4 个时的性能问题。

即使都做到，dense 部分每个 step 也只能再省约 10 ms（TP4，约 2%）。要明显提高 prefill，需要优化 attention / indexer、mHC 的 FP32 elementwise 和 all-reduce。

### 9.6 复现

```bash
# 1. upstream sglang 与 aiter 的独立 worktree（不动 /sgl-workspace 下的工作区）
git -C /sgl-workspace/sglang fetch origin main
git -C /sgl-workspace/sglang worktree add --detach /tmp/sglang_main f78d9ce123
git -C /tmp/sglang_main apply $PYHIP/docs/mxfp8_gfx942/sglang/sglang_gfx942_mxfp8_block128.patch
git -C /sgl-workspace/aiter fetch origin pull/8765/head:refs/remotes/origin/pr8765 pull/7017/head:refs/remotes/origin/pr7017
git -C /sgl-workspace/aiter worktree add --detach /tmp/aiter_pr8765 origin/pr8765
(cd /tmp/aiter_pr8765 && git submodule update --init 3rdparty/composable_kernel)
# PR #7017：gfx942 indexer kernel 文件与 aiter/ops/flydsl/__init__.py 中的导出，再打 launcher 修复
B=$(git -C /sgl-workspace/aiter merge-base origin/pr7017 origin/main)
git -C /sgl-workspace/aiter diff $B origin/pr7017 -- aiter/ops/flydsl/kernels/mqa_logits/ | git -C /tmp/aiter_pr8765 apply
#   __init__.py 的导出与 main 有冲突，两边都保留
git -C /tmp/aiter_pr8765 apply $PYHIP/docs/mxfp8_gfx942/sglang/aiter_pr7017_gfx942_launch_cached.patch

# 2. 依赖装到独立目录（--no-deps，不碰 torch）
#    sgl_kernel：在 python/sglang/kernels/aot 下用 pyproject_rocm.toml，
#    AMDGPU_TARGET=gfx942 python setup_rocm.py bdist_wheel，然后安装生成的 wheel
pip install --no-deps --target /tmp/sgl_env/site transformers==5.19.0 huggingface_hub==1.33.0 \
    tokenizers==0.23.2 safetensors==0.8.0 "hf-xet>=1.6" "click>=8.4.2" meteorjson blake3 \
    sgl-deepseek-recipe==0.2.3 timm==1.0.25

# 3. 模型下载到 /dev/shm/DeepSeek-V4.1-Flash，然后启动与评测
cd tests/contrib/gemm/mxfp8_gfx942/sglang
./launch_v41.sh 30000 /tmp/s1.log                                                                # S1 + PR #8765
SGLANG_GFX942_MXFP8_BLOCK128=0 ./launch_v41.sh 30000 /tmp/tri.log --fp8-gemm-backend triton   # 之前的 MXFP8（Triton，补丁带调优配置）
SGLANG_GFX942_MXFP8_BLOCK128=0 ./launch_v41.sh 30000 /tmp/bf16.log                             # BF16 展开
source env.sh
python gsm8k_eval.py --port 30000 --out /tmp/gsm8k_s1_run1.json
python aggregate_gsm8k.py /tmp
python bench_prefill.py --port 30000 --num 32 --len 8192 --seed 1
python profile_prefill.py --port 30000 --out /tmp/prof_s1

# 4. 9.5 节：16K prefill（chunk 16384），TP8 用 GPU 0–7
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TP=8 EP=8 CHUNK=16384 ./launch_v41.sh 30000 /tmp/s1_tp8.log
python bench_prefill.py --port 30000 --num 32 --len 16384 --seed 1
python profile_prefill.py --port 30000 --out /tmp/prof16k_s1_tp8 --len 16384
#    GEMM 级对比与 FP8 / BF16 上限（单 GPU）
HIP_VISIBLE_DEVICES=7 python bench_linears.py --tp 4 8 --ms 1 64 1024 16384 --split
HIP_VISIBLE_DEVICES=6 python bench_fp8_vs_bf16_ideal.py
#    Triton 32×32 调优（结果已在补丁的 configs 中；重新调时把生成的 JSON 拷进 configs 目录）
python tune_triton_block32.py --out /tmp/tune --gpus 4,5,6,7
cp /tmp/tune/N=*.json /tmp/sglang_main/python/sglang/kernels/ops/gemm/configs/

# 单测（GPU 上）
cd /tmp/sglang_main/test/registered/unit/layers/quantization && python test_mxfp8_block128_gfx942.py
```
