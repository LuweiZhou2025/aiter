# gfx942 上 MXFP8（UE8M0 32×32）FP8 权重的精度：转换方案与验证

日期：2026-12-16。硬件：MI300X（gfx942，304 CU，750 W）。模型：DeepSeek-V4.1-Flash。

本文是 pyhip `docs/mxfp8_gfx942/mxfp8_gemm_gfx942_design.md` 中与精度有关的设计和验证：

- V4.1-Flash 的 MXFP8 权重和激活怎样转成本仓库 gfx942 FlyDSL a8w8 blockscale kernel（PR #8765）用的 128×128 blockscale 格式，误差有多大（第 1–5 节）；
- kernel 的 BF16 输出怎样舍入，本分支对 kernel 的改动有没有改变输出（第 6 节）；
- 端到端：sglang 加载时转换与 GSM8K（第 7 节）。

kernel 性能的分析见原文。

代码：

- GEMM kernel：[gemm_a8w8_blockscale_8wave_gfx942.py](../../aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave_gfx942.py)，即 PR #8765 的 2x4-LDS pf1 kernel，加上本分支 gfx942-blockscale-epilogue-tiles 的 3 个 commit（6.2 节）；
- 权重转换、激活量化与 GEMM 入口的参考实现：pyhip `src/contrib/flydsl/gemm_mxfp8_gfx942.py`，单测 pyhip `tests/contrib/gemm/test_mxfp8_gfx942.py`；
- sglang 集成：sglang `python/sglang/srt/layers/quantization/mxfp8_block128_gfx942.py`，本地分支 gfx942-mxfp8-block128 的 commit d174565bb2（基于 upstream main f78d9ce123）；
- 精度脚本：pyhip `tests/contrib/gemm/mxfp8_gfx942/`。

## 0. 结论

| 问题 | 结论 |
|---|---|
| V4.1-Flash 的 FP8 权重是什么格式 | E4M3FN 元素 `[N, K]` + UE8M0 scale `[N/32, K/32]`，即 32×32 块（`weight_block_size [32, 32]`，`scale_fmt ue8m0`），激活 dynamic。沿 K 每 32 个一个 2 的幂 scale，和 OCP MXFP8（1×32）同一类。 |
| gfx942 能否直接算 | 不能。MFMA 只接受 E4M3FNUZ，没有带 block scale 的 MFMA。 |
| 采用的转换 | **离线**把每个 32×32 块的 UE8M0 scale 相对所在 128×128 块的最大指数，以 2 的幂折进 FP8 字节（RNE 到 FNUZ），每个 128×128 块留一个 2 的幂 FP32 scale。之后就是标准 a8w8 128×128 blockscale 格式，直接用 PR #8765 的 kernel。 |
| 精度损失 | 9 层 × 8 类真实 GEMM 权重：权重相对误差 ≤ 3.9e-6，GEMM 输出增加的误差 ≤ 3.9e-6，比 FP8 激活量化本身的误差（约 2.5e-2）小 4 个数量级。 |
| 128 blockwise 和"类 MXFP4"哪个更准 | 都用 2 的幂折叠时，128×128 块总体比 per-channel（类 fd2）更准：per-channel 的误差在 7 类 GEMM 上是它的 1.2–3.4 倍，wq_b 上两者相当（两者都可忽略）。32×128 块最准（约为 128×128 的一半），但要改 kernel。**FP32 amax 重新量化（非 2 的幂 scale）不可用**：权重误差 2.5e-2，GEMM 误差 +40%。 |
| 激活怎么转 | BF16 直接动态量化成 1×128、FP32 scale（amax/240）的 E4M3FNUZ。实测精度不低于 V4.1 原生的 1×32 UE8M0 MXFP8 激活（GEMM 输出相对 L2 误差：普通输入 2.27–2.56e-2 vs 2.54–2.67e-2；有离群通道时 1.3e-2 vs 2.7e-2）。 |
| BF16 输出舍入 | PR head 用 `acc.to(BFloat16)`（LLVM 的 RNE，正确处理 NaN）。本分支的 commit 85a479be9 改用整数 RNE，与 aiter main 上 gfx942 FlyDSL MoE blockscale 的 epilogue 相同，快 1–4%：非 NaN 值与 PyTorch `.to(bfloat16)` 逐位相同，代价是 FP32 scale 为 0x7FFFFFFF / 0xFFFFFFFF 这类 NaN 时输出变成 ±0。截断有 −2.8e-3 的系统偏差，不采用。见 6.1 节。 |
| 本分支 kernel 改动的精度 | PR #8765 替换的 20,667 行 MI300X tuned 行上，256×256、128×256、256×128 三种 tile 的 BF16 输出全部与 PR head 逐位相同，errRatio 都是 0。PR 单测 112 行中每种 tile 的误差都等于 CK（最大 5.9e-6）。小 tile 的 FP16 输出最多差 1 ulp。见 6.2 节。 |
| GSM8K（V4.1-Flash 全模型，TP4 + EP4） | S1 86.43%（8 次平均），之前的 MXFP8（Triton 32×32）86.37%（8 次），BF16 展开 86.31%（7 次）。S1 − Triton = +0.06 点，95% 置信区间 [−0.62, +0.74]，没有可测的精度差别。见 7.2 节。 |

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

参考：vLLM 的 Humming 在 Hopper（同样没有 block-scale FP8 MMA）上，"把 E8M0 融合进解码"（`use_fused_e8m0_scale`，余量同样是 11 个 binade）只对 E2M1 权重启用；MXFP8 权重原样进 MMA，group scale 在累加器上每 32 K 乘一次（`humming/config/config.py`、`include/humming/mma/wgmma.cuh` 的 `scale_d` 复位与 `wait_and_promote`）。这对应下面的 S0，本文最终没有采用它（见第 5 节）。

## 2. 权重转换

### 2.1 候选方案

记 x 为 E4M3FN 元素值，c 为它所在 32×32 块的 UE8M0 code，真值 w = x · 2^(c−127)。

| 方案 | 做法 | gfx942 kernel |
|---|---|---|
| S0 精确 | 保留 32×32 scale；FN 字节当 FNUZ 用（只修 −0） | 每 32 K 一次在累加器上乘 scale，需要新 kernel（第 5 节） |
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

相对 Frobenius 误差 ‖W' − W‖/‖W‖，W 为 S0 精确值；每类 GEMM 取 9 层中的最大值（pyhip `accuracy_dsv41.py`）：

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

pyhip 的参考实现：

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
- 单测（pyhip `test_mxfp8_gfx942.py`）覆盖：δ=0 的块逐字节不变；正规区逐值精确、次正规区误差 ≤ 2^-11 · S；NaN 拒绝；32×32 和 1×32 两种 scale 布局；
- sglang 中的同一转换见 7.1 节，在 V4.1 真实权重上与 pyhip 逐字节相同。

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
- "实测 kernel"列是 pyhip `gemm_mxfp8_gfx942` 在 GPU 上的真实输出（aiter HIP 量化 + pyhip 中 PR #8765 pf1 kernel 的副本 + RNE BF16，非 NaN 输出与 PR #8765 和本分支的 kernel 逐位相同），与仿真的 A1×S1 一致，差别来自 BF16 输出舍入；
- 输出舍入的影响（4096 × 5120 × 2048，randn，6.1 节）：RNE 本身的误差 rel L2 为 1.66e-3。截断是 3.30e-3，并有 −2.8e-3 的系统偏差（输出整体向零缩小）。加上激活量化后，截断只让总误差从 2.557e-2 增加到 2.573e-2（+0.6%），但偏差的符号一致，不会像随机误差那样在累加中抵消；
- 局限：代理激活不是真实 hidden state，最终结论需要端到端评测确认（GSM8K 见 7.2 节）。

## 5. 为什么不用精确的 S0

S0 保留 32×32 scale，结果逐位精确，但在 gfx942 上需要：

1. 每 32 K（即每条 16x16x32 MFMA）在累加器上乘一次 scale：每条 MFMA 产生每 lane 4 个输出，要配 4 条 FP32 FMA（4×4 = 16 周期，等于 MFMA 本身），即使用 `v_pk_fma_f32` 也要 2 条，VALU 时间约为 MFMA 的 50%。pf1 现在每 128 K 才乘一次，每条 MFMA 配 1 条 FMA（约 25%）。如果激活也是 1×32 MX，scale 是 sa·sw 的外积，还要再加乘法，VALU 接近 MFMA 的 100%；
2. 一条 MFMA 的 32 个 K 必须正好落在一个 group 内。pf1 的 K 映射（`ds_read_b128` 后按 8 字节拆分）让一条 MFMA 覆盖 K {0–7, 16–23, 32–39, 48–55}，横跨两个 group，必须改映射（例如 A 改用 `ds_read_b64`）；
3. 以上都需要一个新 kernel，而它换来的精度提升在第 4 节的数据里看不到（S1 已比激活量化误差小 4 个数量级）。

S5（32×128）是可选的折中：误差约为 S1 的一半，kernel 只需把 ScaleB 改成按 32 行条带取，hot loop 不变。目前没有必要。

## 6. kernel 输出与本分支改动的精度

### 6.1 BF16 输出舍入

PR kernel 用 `acc.to(BFloat16)` 转换。gfx942 没有 `v_cvt_pk_bf16_f32`，LLVM 把它展开成：

- 每个元素：`v_bfe_u32` + `v_add3_u32` + `v_cmp_o_f32` + `v_cndmask_b32`（后两条是 NaN 判断）；
- 每两个元素再加一条 `v_perm_b32`；
- 合计每个元素 4.5 条 VALU，一个 tile 里每个 lane 要转 128 个元素。

整数 RNE（pyhip 的 `pack_bf16x2_rne`）只用整数加法舍入（取 bits + 0x7FFF + bit16 的高 16 位），每个元素 2.5 条。三种转换的对比用 pyhip `tests/contrib/gemm/mxfp8_gfx942/pr8765/bf16_rounding_check.py` 测：

- 全部 2^32 个 FP32 位模式与 PyTorch `.to(bfloat16)` 比较；
- GEMM 输出与量化后操作数的 FP64 结果比较（4096 × 5120 × 2048，randn）；
- 在 kernel 输入中注入 NaN。

| | 做法 | 非 NaN 的位模式 | GEMM 输出误差 | NaN 的位模式 |
|---|---|---|---|---|
| 截断（PyHIP 的 `uni_cvt_pk_bf16_f32`，pyhip `rne=False`） | 用 FP32 加法加上位模式 0x8000（一个 2^-134 的次正规数），再取高 16 位。对正规数这个加法不起作用，等于向零截断 | 50.0% 与 PyTorch 不同 | rel L2 3.30e-3，偏差 −2.81e-3，正确舍入的只有 50.1% | 全部保持 NaN |
| 整数 RNE（本分支 commit 85a479be9，pyhip `rne=True`） | bits + 0x7FFF + bit16，取高 16 位 | 全部与 PyTorch 相同 | rel L2 1.66e-3，偏差 −2.5e-6，正确舍入 99.99% | 16,777,214 个中有 65,536 个变成 ±Inf，65,536 个变成 ∓0 |
| LLVM RNE（PR #8765 head 的 `acc.to(BFloat16)`） | 同上，另加 NaN → 0x7FC0，与 PyTorch c10 的 `round_to_nearest_even` 相同 | 全部相同 | 与整数 RNE 逐位相同 | 全部变成 0x7FC0 |

整数 RNE 出错的 NaN 有两类：

- 变成 ±Inf 的是 payload 只在低 16 位的 signaling NaN（0x7F800001–0x7F808000 及对应的负数）；
- 变成 ∓0 的是高 16 位为 0x7FFF / 0xFFFF、低 16 位 ≥ 0x8000 的 NaN。加 0x8000 的进位穿过全 1 的尾数和指数，进到符号位（0x7FFF8000 → 0x80000000）或溢出 32 位（0xFFFF8000 → 0）。

所以 quiet NaN 也不一定安全。在 kernel 里注入 NaN（M = N = K = 256）的结果：

- FP8 数据中的 NaN（FNUZ 0x80）经过 MFMA 后是 0xFFC00000；scale 为 canonical NaN，或为 signaling NaN（乘法会把它变成 quiet NaN）时，三种转换都输出 NaN；
- 但硬件的乘法和 FMA 会保留 NaN 的 payload。FP32 scale 为 0x7FFFFFFF 或 0xFFFFFFFF（例如用 0xFF 填充的未初始化内存）时，受影响的 32768 个输出在整数 RNE 下全部变成 −0 / +0；LLVM RNE 输出 0x7FC0，截断输出 0x7FFF / 0xFFFF，都是 NaN。

S1 流程的 scale 都是算出来的：权重是 2^(E−126)，激活是 amax/240。来自 BF16 数据的 NaN 低 16 位为 0，不会进位。因此只有 scale 内存本身出错时才会遇到，但这时整数 RNE 会把错误掩盖成 0。要让 NaN 正确，必须用原值判断再选择（LLVM 的 `v_cmp_o_f32` + `v_cndmask_b32`），因为只看加法结果，无法区分 NaN 进位得到的 ±0 和真正的 ±0。

在经 LDS 合并写的 epilogue（commit 895d0d7f3）之上，整数 RNE 让 kernel 再快 1–4%，这部分收益正好来自去掉 NaN 判断。aiter main 上的 BF16 舍入（origin/main 9f4fc739a，2026-12-16）：

| 做法 | 用在哪里 |
|---|---|
| 整数 RNE，不判断 NaN | FlyDSL gfx942 FP8 blockscale MoE 的 epilogue（`moe_a8w8_blockscale_gfx942/helpers.py` 的 `pack_bf16x2_rne`，#9366，2026-12-15；注释只提到 ±Inf，没有提到 ±0）；`csrc/cpp_itfs/pa/pa_common.cuh` 与 `csrc/include/attention_common.cuh`（注释是 "BF16 RNE with no nan/inf check"）；dsv4_dequant_gather_k.cu、kpool_compress.cu、mla/opus_mla_decode_fwd.cu；FlyDSL 的 layernorm（非硬件路径）、mhc_seam 快路径、qsa/sparse_prefill_common.py、moe_gemm_2stage 的 `_SIMPLIFIED_BF16_RTE` |
| 整数 RNE，判断 NaN | CK blockscale split-K reduce、fused_indexed_gated_residual.cu、mhc_post_pre_gfx950.cu、opus.hpp 的 mode 5、rope_common.h |
| CK 的 `CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT`（optCompilerConfig.json） | cktile GEMM 模块为 5（standard_cnan：RNE，NaN 输出 canonical NaN）；MHA 模块为 4（rta_asm：最近舍入、平局远离零，判断 NaN）；libmha_bwd 为 0（standard） |
| 截断 | 只用于 attention kernel 的 MFMA 操作数打包（fmha_bwd_gfx942、fmha_gfx1201、hstu）和 gdr_prefill，GEMM 输出不用 |

aiter 自己的 gfx942 FlyDSL blockscale MoE 已经在 epilogue 用不判断 NaN 的整数 RNE，因此本分支也改用整数 RNE（commit 85a479be9），FP16 仍用硬件转换。kernel 注释写明了 NaN 的行为（可能变成 ±Inf 或 ±0）。改完后 `exact` 的 28 项与改之前逐位相同（数据中没有 NaN）。如果 reviewer 要求保留 NaN，就回到 `acc.to(BFloat16)`，只损失 1–4%。

### 6.2 本分支 3 个 commit 的精度验证

本分支在 PR #8765 head（d65d54b75）之上有 3 个 commit：

- 895d0d7f3：epilogue 把 C tile 经 LDS 暂存，每条 `buffer_store_dwordx4` 写整行；
- 85a479be9：BF16 输出改用整数 RNE（6.1 节）；
- 1d04410f2：128×256 / 256×128 tile 作为 tuner 候选（kernelId 4 / 5 是 128×256、6 / 7 是 256×128，plain / preshuffled B），256×256 的输出与改动前逐位相同。

方法（脚本在 pyhip `tests/contrib/gemm/mxfp8_gfx942/pr8765/`）：

- 旧 kernel 是 PR head 的源码，新 kernel 是本分支的；
- 输入用 tuner 的 `generate_data`（seed 0）。errRatio 是 `checkAllclose`（rtol = atol = 1e-2）相对 tuner `run_torch` 的不一致比例；
- `pr8765_regression.py exact`：7 个带 M / N 尾块的形状 × 2 种 B 布局 × BF16 / FP16，共 28 项，逐位比较，并检查 C 之后的保护区没有被写、C 的每个元素都写到了；`--tile` 改测小 tile；
- `pr8765_rows_bench.py`：PR #8765 相对它合并的 main（4891e69e1）在 19 张 tuned 表里把 20,912 行换成了 gfx942 FlyDSL kernel（`replaced_rows.py`）。其中 MI300X（cu_num 304）的 20,667 行全部重跑，每行比较三种 tile 与 PR head 的 BF16 输出；
- PR 单测 [op_tests/test_gemm_a8w8_blockscale.py](../../op_tests/test_gemm_a8w8_blockscale.py)：4 组 (N, K) × 7 个 M × 2 种 B 布局 × 2 种数据分布，共 112 行，每个 gfx942 tile 都跑。

结果：

- 20,667 行中，三种 tile 的 BF16 输出都与 PR head 逐位相同，errRatio 都是 0（与表中 PR 行记录的一样），calc_diff ≤ 8.9e-9；
- `exact`（old 为 PR head）：三种 tile 各 28 项都通过，256×256 的 FP16 也与 PR head 逐位相同；
- 小 tile 的 FP16 最多差 1 ulp。LLVM 把 FIFO drain 的 FMA 与 FP16 转换融合成 `v_fma_mixlo_f16` / `v_fma_mixhi_f16`（每个 lane 8 个值），只舍入一次；其余元素先舍入到 FP32 再转换。被 drain 的 C 元素随 tile 不同，所以只在 FP16 舍入中点附近不同，例如 4097 × 4096 × 512 上 16.8M 个元素中有 65 个（128×256）。256×256 本身也有这种融合；
- PR 单测 112 行：三种 tile 的 err 都等于 CK 的 err（最大 5.9e-6）；
- sglang 的单测通过（7.1 节）；
- tuned 表切到小 tile 的 395 行（另一个本地分支 gfx942-blockscale-tiles-tuned-rows，commit 64ce31751）：BF16 输出同样与 PR 分支逐位相同，errRatio 不变。经 aiter 的 tuned dispatch 抽样 24 行（`gemm_a8w8_blockscale` / `gemm_a8w8_blockscale_bpreshuffle`），输出也与 PR head kernel 逐位相同；
- cu_num 80（MI308X）的 245 行没有 MI308X 可测，没有验证。

## 7. 端到端：sglang 与 GSM8K

### 7.1 sglang 加载时转换

sglang 的改动在本地分支 gfx942-mxfp8-block128（commit d174565bb2，基于 upstream main f78d9ce123）：

| 文件 | 改动 |
|---|---|
| `srt/layers/quantization/mxfp8_block128_gfx942.py`（新） | 平台判断、S1 转换、GEMM 入口 |
| `srt/layers/quantization/fp8.py` | `Fp8LinearMethod` 三处挂钩：`__init__` 判断是否启用；`process_weights_after_loading_block_quant` 转换后直接返回，不再走 FNUZ 归一化和 BF16 展开；`apply` 转到新的 linear |
| `srt/environ.py` | `SGLANG_GFX942_MXFP8_BLOCK128`（默认 1）、`SGLANG_GFX942_MXFP8_BLOCK128_FLYDSL_MIN_M`（默认 8192） |
| `test/registered/unit/layers/quantization/test_mxfp8_block128_gfx942.py`（新） | 5 个单测：误差界；δ = 0 的块逐字节不变；NaN 与非 2 的幂 scale 报错；两条 GEMM 路径与参考一致；开关关闭时不转换 |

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

不转换的层：wo_a 在 gfx942 上 upstream 本来就是 BF16；routed expert 是 FP4。

GEMM：激活用 aiter `per_1x128` 量化（`transpose_scale=True`，scale 在内存中就是 kernel 要的 `[K/128, M]`）。M ≥ 8192 且补齐后的 K ≥ 512 时走 PR #8765 的 `run_gemm_a8w8_blockscale`，其余走 aiter `gemm_a8w8_blockscale_bpreshuffle`。两者使用同一份权重、激活和 scale，在测过的 5 个形状 × 11 个 M 上输出逐位相同。

### 7.2 GSM8K

三种配置只在 dense FP8 linear 上不同，MoE、attention、indexer、engram 完全一样：

| 配置 | 开关 | dense FP8 linear |
|---|---|---|
| **S1 + PR #8765**（本方案） | 默认，gfx942 上自动启用 | 加载时 32×32 → 128×128 FNUZ（S1）；激活 1×128、FP32 scale（A1）；M ≥ 8192 用 PR #8765 FlyDSL pf1，M < 8192 用 aiter CK bpreshuffle |
| 之前的 MXFP8（Triton） | `SGLANG_GFX942_MXFP8_BLOCK128=0 --fp8-gemm-backend triton` | 权重保持 32×32（FNUZ，scale ×2）；激活 1×32 UE8M0（FNUZ 上限 224）；Triton `_w8a8_block_fp8_matmul` |
| BF16 展开（upstream 当前 gfx942 默认） | `SGLANG_GFX942_MXFP8_BLOCK128=0` | 权重反量化成 BF16，激活不量化，hipBLASLt |

环境：

- sglang 为 upstream main f78d9ce123 加 7.1 节的改动。Triton 一行另外需要 sglang 中 Triton 基线的修复（ROCm 上 1×32 激活量化的 NameError 等），这些不在 commit d174565bb2 中；
- aiter 为 PR #8765 head（d65d54b75）加 PR #7017 的 gfx942 FP4 indexer kernel，FlyDSL 0.5.5。本分支的 3 个 commit 在非 NaN 输入上不改变 BF16 输出（6.2 节），结果同样适用；
- 模型为 HF `deepseek-ai/DeepSeek-V4.1-Flash`，TP4 + EP4（GPU 4–7）。

方法：使用 sglang `few_shot_gsm8k` 的 prompt（8-shot completion，不走 chat template），greedy，`max_new_tokens 512`，全部 1319 题，256 并发。pyhip `tests/contrib/gemm/mxfp8_gfx942/sglang/gsm8k_eval.py` 保存每题的输出。

同一配置重复运行，结果也不相同：dsv4 后端的输出随 batch 组成变化（upstream 文档说明它不保证逐位确定），两次运行之间约 12% 的题目对错翻转，单次准确率有约 ±1 个点的波动。所以每种配置跑 7–8 次取平均：

| 配置 | 次数 | 平均 | 标准差 | 范围 |
|---|---|---|---|---|
| **S1 + PR #8765** | 8 | **86.43%** | 0.80 | 84.76–87.34 |
| 之前的 MXFP8（Triton） | 8 | 86.37% | 0.57 | 85.22–87.04 |
| BF16 展开 | 7 | 86.31% | 0.86 | 85.52–87.64 |

每次的准确率（%）：

| 配置 | 第 1–8 次 |
|---|---|
| S1 + PR #8765 | 85.82、84.76、86.81、86.73、86.81、86.81、87.34、86.35 |
| 之前的 MXFP8（Triton） | 87.04、85.22、86.50、86.28、86.96、86.20、86.20、86.58 |
| BF16 展开 | 85.75、85.82、85.52、87.41、87.64、85.82、86.20 |

- S1 − Triton = +0.06 点，95% 置信区间 [−0.62, +0.74]；S1 − BF16 展开 = +0.12 点，[−0.73, +0.96]。三者之间没有可测的差别。
- 这与第 4 节一致：A1×S1 的 GEMM 误差不高于原生 1×32 MX（A3）。连激活不量化的 BF16 展开也看不出差别，说明在 GSM8K 上 dense FP8 GEMM 不是精度瓶颈。
- 绝对值（约 86.4%）低于 upstream 在 MI35x 上的 91.1%（TP4，FP4 expert 原生计算，DSpark）。差别来自其他部分（FP4 expert 转 FP8 后 MoE 激活按 1×128 量化、Triton decode attention、未合入的 gfx942 indexer kernel 等）。这些在三种配置中相同，与本方案无关。
- Triton 基线按每 rank 形状调优之后又跑了一次，86.20%，在上面 Triton 的范围内。

## 8. 复现

```bash
# pyhip 环境：venv 里的 FlyDSL 太旧，使用独立安装的 0.5.5，并让 pyhip 可导入（$PYHIP 为 pyhip 仓库）
pip install --no-deps --target /tmp/flydsl_055 flydsl==0.5.5
mkdir -p /tmp/pyhip_path && ln -sfn $PYHIP/src /tmp/pyhip_path/pyhip
export PYTHONPATH=/tmp/flydsl_055:/tmp/pyhip_path

# 第 2 节：转换的单测（--import-mode=importlib：tests/triton 会遮住真正的 triton 包）
cd $PYHIP && python -m pytest -q --import-mode=importlib tests/contrib/gemm/test_mxfp8_gfx942.py -k mxfp8

# 第 2、4 节：V4.1-Flash 真实权重的精度研究（按需用 HTTP range 下载单个张量，缓存到 ~/.cache/dsv41_fp8）
cd $PYHIP/tests/contrib/gemm/mxfp8_gfx942
python accuracy_dsv41.py 0 1 2 5 10 19 20 30 39 [--outliers]

# 第 6 节的脚本要用 /tmp/aiter_pr8765 作为 aiter
source $PYHIP/tests/contrib/gemm/mxfp8_gfx942/sglang/env.sh

# 6.1 节：截断 / 整数 RNE / LLVM RNE 的精度与 NaN 行为
cd pr8765 && python bf16_rounding_check.py

# 6.2 节：本分支 kernel 与 PR head 的逐位比较（old 为 PR head 的 kernel 源码）
git -C /tmp/aiter_pr8765 show d65d54b75:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave_gfx942.py > /tmp/pr8765_head.py
python pr8765_regression.py exact --old /tmp/pr8765_head.py
python pr8765_regression.py exact --old /tmp/pr8765_head.py --tile 128x256      # 以及 256x128
(cd /tmp/aiter_pr8765 && python op_tests/test_gemm_a8w8_blockscale.py -m 1 33 256 1000 4096 8192 16384 \
    -nk 24576,1536 1792,5120 8192,1280 5120,2048 --ck_preshuffle True False --table)
#   PR #8765 替换的全部 tuned 行（每张 GPU 一个分片）
(cd /tmp/aiter_pr8765 && python3 $PYHIP/tests/contrib/gemm/mxfp8_gfx942/pr8765/replaced_rows.py --out /tmp/rows.json)
for i in 0 1 2 3 4 5 6 7; do HIP_VISIBLE_DEVICES=$i python pr8765_rows_bench.py --rows /tmp/rows.json \
    --old /tmp/pr8765_head.py --shard $i --nshards 8 --out /tmp/rows_$i.jsonl & done; wait
python pr8765_rows_summary.py /tmp/rows_*.jsonl --csv /tmp/rows.csv

# 7.1 节：sglang 单测（GPU 上）
cd /tmp/sglang_main/test/registered/unit/layers/quantization && python test_mxfp8_block128_gfx942.py

# 7.2 节：GSM8K（模型在 /dev/shm/DeepSeek-V4.1-Flash）
cd $PYHIP/tests/contrib/gemm/mxfp8_gfx942/sglang
./launch_v41.sh 30000 /tmp/s1.log                                                                # S1 + PR #8765
SGLANG_GFX942_MXFP8_BLOCK128=0 ./launch_v41.sh 30000 /tmp/tri.log --fp8-gemm-backend triton   # 之前的 MXFP8（Triton）
SGLANG_GFX942_MXFP8_BLOCK128=0 ./launch_v41.sh 30000 /tmp/bf16.log                             # BF16 展开
source env.sh
python gsm8k_eval.py --port 30000 --out /tmp/gsm8k_s1_run1.json
python aggregate_gsm8k.py /tmp
```

## 9. 局限与后续

- 第 4 节用的是代理激活，不是真实 hidden state。端到端只测了 GSM8K；更长上下文和其他任务（MMLU、长文本）还没测；
- 整数 RNE 的代价是 FP32 scale 为某些 NaN 位模式时输出变成 ±0 / ±Inf（6.1 节）。如果需要保留 NaN，回到 `acc.to(BFloat16)`，kernel 慢 1–4%；
- 如果以后有误差更敏感的模型，S5（32×128）的误差约为 S1 的一半，kernel 只需把 ScaleB 改成按 32 行条带取（第 5 节）；
- cu_num 80（MI308X）的 tuned 行没有在 MI308X 上验证（6.2 节）。
