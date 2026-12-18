# aiter 统一入口 `gemm_a16w8_blockscale_bpreshuffle` 与 `--rerank` 调优（DeepSeek-V4.1-Flash TP4，MI300X）

日期：2026-12-18。硬件：MI300X（gfx942，304 CU，750 W）。

## 0. 结论

- **调用方式**：sglang 对转换后的 128×128 FP8 权重只调用一次 `aiter.gemm_a16w8_blockscale_bpreshuffle`，kernel 全部由 aiter 选：
  - M ≤ 64 时用 FlyDSL A16W8，激活不量化。64 由环境变量 `AITER_A16W8_BLOCKSCALE_MAX_M` 控制。
  - 其余情况下，先做 1×128 激活量化，再由调优表从 CK / CKTile / ASM / OPUS / FlyDSL 中选 A8W8 kernel。
  - sglang 里原来的 8192 阈值和 K < 512 的规则都删掉了。
- **调优问题**：aiter 自带 tuner 选出的 kernel，在实际用法下有的比默认 CK 还慢，最多慢 1.33 倍。原因是 tuner 用一直留在 cache 里的输入计时。
  - 为此给 tuner 加了 `--rerank`：按实际用法重新计时，即量化后接 GEMM、冷权重、CUDA graph，并额外测一个非对齐的 M。
  - TP4 的 7 个形状（共 112 行）用 `--rerank` 调出。之后又补了 CP4 prefill 的 2 个形状（32 行）。
- **收益**：
  - **kernel 级**：M = 65–8192 时，7 个形状比原来的 sglang 路径快 1.0–2.8 倍。
  - **端到端**：
    - prefill 512 / 2048 token 的吞吐分别 +8.5% 和 +22%；
    - 8192 token 单并发持平，8192 token 4 并发 +4.8%；
    - decode 的 TPOT 基本持平。
  - **精度**：GSM8K 0.862，在历史范围 0.848–0.873 之内。

## 1. kernel 选择

```
sglang block128_fnuz_linear(x, W128, scale128)
  -> aiter.gemm_a16w8_blockscale_bpreshuffle(x, W, w_scale, dtype)
       M == 0                                    -> 空输出
       M <= AITER_A16W8_BLOCKSCALE_MAX_M (64)
         且 x、输出都是 BF16，且 gfx942 有可用配置 -> FlyDSL A16W8（BF16 激活，不量化）
       否则                                      -> K 补齐到 128 的倍数
                                                    -> per_group_quant_hip 1x128（transpose_scale）
                                                    -> gemm_a8w8_blockscale_bpreshuffle（按调优表选 kernel）
```

- `AITER_A16W8_BLOCKSCALE_MAX_M=0` 关闭 A16W8。
- A16W8 的配置来自 `aiter/configs/a16w8_blockscale_tuned_gemm.csv`；没有对应行时用默认配置。
- A8W8 的调优行在 `aiter/configs/model_configs/dsv41flash_a8w8_blockscale_bpreshuffle_tuned_gemm.csv`。

## 2. 为什么要 `--rerank`

aiter 自带的 tuner 对每个候选 kernel 反复读同一份输入计时，输入一直留在 cache 里。实际运行时，量化 kernel 刚写完 XQ，GEMM 就去读。

- **缓存状态不同导致排序不同**：XQ 刚写入时，ASM、FlyDSL、OPUS 在 M ≈ 1k 时比 CK 多慢约 10–12 µs。tuner 选出的 kernel 在实际用法下最多慢 1.33 倍，M = 512–8192 区间里有些行比默认 CK 还慢。
- **非对齐 M 会变慢**：CK 的 `256x64x128x256_v1` tile 在 M 不是 64 的倍数时会慢约 60%。只按 2 的幂调 M 发现不了这个问题。例如 wqkv_a 在 M = 992–1016 时要 73 µs，而对齐时是 45 µs。

`--rerank`（`csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py`，aiter commit `5bb80b6a0`）的做法：

1. 每类 kernel（ck、cktile、asm、opus、flydsl）取 stock tuner 排名前 3 的候选（`--rerank-per-lib`）。
2. 对每个候选，把“1×128 量化 + GEMM”放进 CUDA graph 计时：
   - 权重用多份拷贝轮换，总量超过 1 GiB；
   - 每个候选在两个 M 上计时：本行的 M，以及非对齐的 M − 1 − M // 16。
3. 取两个 M 上时间之和最小的候选。
4. 表中写入的 `us` 是本行 M 的时间减去量化时间。

```bash
python csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py \
    --untune_file <untuned.csv> --tune_file <tuned.csv> \
    --preshuffle --libtype all --splitK --mp 8 --shape_grouped --rerank
```

## 3. 结果

### 3.1 kernel 级：原来的 sglang 路径 → 统一入口

- **原来的路径**（sglang `b21c2bfdd0`）：1×128 量化之后，M < 8192 或 K < 512 时走默认 CK，否则走 FlyDSL pf1 256×256。
- **测法**：每次调用前重写 X，权重是冷的，CUDA graph（[unified_ab.py](scripts/unified/unified_ab.py) `--mode old_new --fresh-x`）。
- **数据**：[data/unified/ab3_old_new.json](data/unified/ab3_old_new.json)。

表中数字是加速比，即原来路径的时间 / 新路径的时间：

| 形状 | N × K | M = 65 | 128 | 512 | 1024 | 4096 | 8192 | 16384 | 全部 M 的范围 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| wqkv_a | 1792 × 5120 | 2.46 | 1.98 | 1.21 | 1.17 | 1.26 | 1.00 | 1.02 | 1.00–2.50 |
| wq_b | 8192 × 1280 | 1.18 | 1.02 | 1.09 | 1.12 | 1.16 | 0.98 | 1.00 | 0.98–1.37 |
| wo_b | 5120 × 2048 | 1.31 | 1.11 | 1.23 | 1.13 | 1.10 | 1.00 | 0.96 | 0.96–1.31 |
| shared w13 | 1152 × 5120 | 2.80 | 2.38 | 1.46 | 1.07 | 1.14 | 1.10 | 1.20 | 0.95–2.80 |
| shared w2 | 5120 × 576 | 1.09 | 1.07 | 1.03 | 1.05 | 1.07 | 0.99 | 0.98 | 0.92–1.16 |
| indexer wq_b | 4096 × 1280 | 1.35 | 1.22 | 1.07 | 1.07 | 1.15 | 1.01 | 0.98 | 0.98–1.36 |
| engram wkv | 25600 × 6144 | 1.16 | 1.30 | 1.41 | 1.41 | 1.53 | 1.00 | 1.02 | 1.00–1.67 |

低于 1 的点只出现在 M > 8192（第 4 节）。

### 3.2 A16W8 与“量化 + A8W8”的交叉点

单位 µs，每格依次为 A8W8（含量化）/ A16W8。数据：[data/unified/ab3_split.json](data/unified/ab3_split.json)。

| 形状 | M = 16 | 32 | 48 | 64 | 80 | 96 | 128 | 交叉点 |
|---|---|---|---|---|---|---|---|---|
| wqkv_a | 12.5 / 8.1 | 12.9 / 9.9 | 13.6 / 12.1 | 13.8 / 15.4 | 14.5 / 18.3 | 15.6 / 21.9 | 17.4 / 27.4 | 约 48–64 |
| wq_b | 10.4 / 6.7 | 10.8 / 8.2 | 12.3 / 9.7 | 12.8 / 9.9 | 13.4 / 13.5 | 13.8 / 14.0 | 15.5 / 16.0 | 约 80 |
| wo_b | 11.4 / 6.8 | 11.8 / 8.0 | 12.0 / 9.4 | 12.9 / 10.3 | 14.2 / 12.3 | 14.9 / 13.3 | 15.9 / 20.8 | 约 96–128 |
| shared w13 | 12.1 / 6.6 | 12.4 / 8.6 | 12.3 / 10.8 | 12.7 / 14.2 | 13.2 / 16.5 | 13.6 / 19.6 | 14.3 / 28.6 | 约 48–64 |
| shared w2 | 13.5 / 4.7 | 14.1 / 5.3 | 14.2 / 5.6 | 14.3 / 6.5 | 14.3 / 6.5 | 14.5 / 6.6 | 15.0 / 8.6 | > 128 |
| indexer wq_b | 9.8 / 5.4 | 10.0 / 5.7 | 10.2 / 6.8 | 10.1 / 7.3 | 10.9 / 7.9 | 10.9 / 8.4 | 11.3 / 10.4 | > 128 |
| engram wkv | 49.0 / 45.1 | 51.4 / 51.9 | 56.3 / 72.7 | 60.0 / 79.9 | 76.0 / 145.2 | 74.5 / 150.3 | 80.5 / 203.1 | 约 32 |

全局阈值 64 对大多数形状接近最优。如果改成按形状设阈值，M = 64 时每个 decode step 还能再省约 0.18 ms。

### 3.3 端到端

- **设置**：TP4，GPU 4–7，关闭 radix cache，预热后测。
- **对比的两个版本**：原来的 sglang `b21c2bfdd0`，以及 `976b6a40e8` + 本分支 aiter。
- **脚本**：[e2e_prefill2.sh](scripts/unified/e2e_prefill2.sh)、[e2e_decode2.sh](scripts/unified/e2e_decode2.sh)。

| 场景 | 原来 | 现在 |
|---|---|---|
| prefill 512 token，并发 1 | 3701 tok/s | 4017 tok/s（+8.5%） |
| prefill 2048 token，并发 1 | 11990 tok/s | 14643 tok/s（+22%） |
| prefill 8192 token，并发 1 | 18971 tok/s | 18961 tok/s（持平） |
| prefill 8192 token，并发 4 | 25818 tok/s | 27047 tok/s（+4.8%） |
| prefill 1024 token，并发 8 | 15776 tok/s | 15970 tok/s（+1.2%） |
| decode 中位 TPOT，并发 1 / 32 / 64 / 128（输入 1024，输出 256） | 15.31 / 25.17 / 35.52 / 50.51 ms | 15.26 / 25.15 / 35.95 / 49.04 ms |

GSM8K（1319 题）：0.862，历史范围 0.848–0.873（[data/unified/gsm8k_final.json](data/unified/gsm8k_final.json)）。

### 3.4 正确性检查

- `check_rows.py`：逐行确认调优表中每一行都能命中对应的 kernel，并检查数值。
  - TP4 的 112 行：0 行有问题；
  - 加上 CP4 补的 32 行，共 144 行：0 行有问题。
- aiter CSV 测试：58 个全部通过。
- aiter op test `op_tests/test_flydsl_gemm_a16w8_blockscale_gfx942.py`：通过。它会检查 A16W8 表中本 GPU 的每一行，以及统一入口在 A16W8、A8W8、M = 0 三种情况下的数值。
- sglang 单测：7 个全部通过。

## 4. 遗留问题

- **M > 8192 时有几个点慢于原来的路径**：
  - 现象：w2 在 M = 12000 时为 0.92x，w13 在 M = 12000 时为 0.95x，wo_b 在 M = 16384 时为 0.96x。
  - 原因：aiter 查表时，N > 4096 的形状在 M > 8192 时都用 8192 那一行。
  - 影响：chunk 为 8192 时 M 不会超过 8192，碰不到这几个点。
- **ASM split-K 行不可逐位复现**：
  - 涉及 wqkv_a、w13 的小 M 行（M ≤ 256），它们选的是 ASM split-K，部分和用 BF16 累加。
  - 结果不能逐位复现，误差约为 BF16 舍入的 3 倍，但仍比 FP8 激活量化本身的误差小约 5 倍。
  - 需要确定性输出时，可以不带 `--splitK` 重新调。
- **A16W8 的阈值**：现在是全局 64，没有按形状设（见 3.2 节）。

## 5. 提交（本地，未 push）

- aiter：
  - `5bb80b6a0`：tuner 加 `--rerank`。
  - `b7f972e44`：统一入口 `gemm_a16w8_blockscale_bpreshuffle`、TP4 调优表、op test。
  - `70302984a`：CP4 prefill 的 2 个形状（5120×8192、32768×1280）的 A8W8 与 A16W8 行。
- sglang：`976b6a40e8`，`block128_fnuz_linear` 只调用 aiter 的统一入口。

## 6. 脚本

| 脚本 | 说明 |
|---|---|
| [unified_ab.py](scripts/unified/unified_ab.py) | `--mode old_new`：原来的路径与统一入口对比<br>`--mode split`：A16W8 与“量化 + A8W8”对比 |
| [check_rows.py](scripts/unified/check_rows.py) | 逐行检查调优表：在本行 M 和会补齐到本行的 M 上都命中对应 kernel，输出与反量化的 FP32 参考一致 |
| [rerank.py](scripts/unified/rerank.py) | 离线重排：读 tuner 的 profile CSV，按实际用法重新计时候选（`--rerank` 的原型） |
| [prof_cases.py](scripts/unified/prof_cases.py) | 用 torch profiler 看新旧路径各 kernel 的时间，对比热权重（一份）与冷权重（多份拷贝） |
