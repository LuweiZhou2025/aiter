# DeepSeek-V4.1-Flash 在 gfx942 上的 dense FP8 GEMM：文档汇总

本目录汇总 2026-12-14 至 12-19 这次工作的文档、脚本和数据。

- 硬件：MI300X（gfx942，304 CU，750 W）。
- 代码：
  - aiter：分支 `gfx942-a16w8-blockscale-small-m`，基于 PR #8765。
  - sglang：分支 `gfx942-mxfp8-block128`，基于 upstream `f78d9ce123`。

## 文档

建议按下表顺序阅读。

| 文档 | 内容 |
|---|---|
| [summary.md](summary.md) | **总结**：<br>• blockwise 与 PTPC、原生 MXFP8 相对 BF16 参考的精度<br>• 替换前后的性能，推算到 MI325X，以及端到端收益估计<br>• sglang 集成与 aiter 主要接口 |
| [deepseek_v4_dense_gemm_trace.md](deepseek_v4_dense_gemm_trace.md) | 按 MI325X 上的 prefill / decode trace 分析 DeepSeek-V4.1-Flash 的 dense GEMM：每个投影的形状、调用次数、kernel 与时间，以及权重量化、融合和共享专家的执行方式 |
| [mxfp8_weight_conversion_design.md](mxfp8_weight_conversion_design.md) | 设计文档，包括：<br>• UE8M0 32×32 FP8 权重转成 128×128 FNUZ 的方案和误差分析<br>• PR #8765 prefill kernel 的调优与 ATT 分析（第 5 节，含 epilogue 合并写、BF16 舍入、更小的 tile）<br>• sglang 集成、GSM8K、Triton 基线调优、TP4 / TP8 与 16K prefill（第 9 节） |
| [mxfp8_gfx942_accuracy.md](mxfp8_gfx942_accuracy.md) | 转换方案的精度验证：权重级、GEMM 级、BF16 输出舍入、本分支 commit 的逐位比较，以及端到端 GSM8K |
| [01_a16w8_small_m_roofline.md](01_a16w8_small_m_roofline.md) | FlyDSL A16W8 在小 M（4 / 8 / 16）下的 kernel 时间与 roofline 差距，以及 ATT 拆分 |
| [02_tp4_prefill_decode_flydsl_vs_triton.md](02_tp4_prefill_decode_flydsl_vs_triton.md) | TP4 下 FlyDSL FP8 GEMM 在大 M / 小 M 时的 roofline，以及与调优后的 Triton MXFP8 的对比 |
| [03_unified_a16w8_entry_and_rerank.md](03_unified_a16w8_entry_and_rerank.md) | aiter 统一入口（M ≤ 64 走 A16W8，否则量化后走 A8W8）、tuner 的 `--rerank`，以及 kernel 级和端到端结果 |
| [04_trace_rows_kernel_level_mi300x.md](04_trace_rows_kernel_level_mi300x.md) | trace 第 2 节的 14 行在 MI300X 上按 kernel 复测：旧路径（Triton、hipBLASLt BF16）先在本机调优，再与新路径对比 |

## 脚本与数据

| 目录 | 内容 |
|---|---|
| [scripts/](scripts/) | 01、02 的测试脚本：`common.py`、`bench_decode.py`、`bench_prefill.py`、`make_tables.py`、`peak_fp8.py`、`probe_paths.py`、`*.hip`<br>04 的脚本：`bench_trace_rows.py`、`tune_old_triton.py`、`tune_old_bf16.py`<br>总结的脚本：`accuracy_schemes.py`、`trace_spans.py` |
| [scripts/att/](scripts/att/) | 设计文档 5.6 节的 ATT 与探测脚本 |
| [scripts/sglang/](scripts/sglang/) | 设计文档第 9 节的 sglang 启动、评测、Triton 调优脚本 |
| [scripts/unified/](scripts/unified/) | 03 的对比、逐行检查、重排和端到端脚本 |
| [data/](data/) | 01、02 的结果：`decode_tp4_*`、`prefill_m16384_*`、`peak_fp8.json`、`probe_paths.txt`、`tables.md`<br>04 的结果：`trace_rows_*.json`、`triton_mi300x/`、`bf16_mi300x.json`、`tunableop_mi300x.csv`<br>总结的结果：`accuracy_schemes.json` |
| [data/unified/](data/unified/) | 03 的结果 |

不少脚本里写的是绝对路径，例如 `/tmp/sgl_env`、`/tmp/a16w8`、`/dev/shm/DeepSeek-V4.1-Flash`，换机器时需要改。

## 相关 commit（均为本地，未 push）

aiter，分支 `gfx942-a16w8-blockscale-small-m`：

| commit | 内容 |
|---|---|
| `895d0d7f3` | blockscale epilogue 经 LDS 合并写 |
| `85a479be9` | BF16 epilogue 改用整数运算舍入 |
| `1d04410f2` | 加入 128×256、256×128 tile 作为调优候选 |
| `6f689c2d0`、`0f16aec8b`、`7b0d37559` | gfx942 小 M A16W8 blockscale GEMM |
| `1e2214136` | A16W8 的调优表与 tuner |
| `5bb80b6a0` | A8W8 tuner 加 `--rerank` |
| `b7f972e44` | 统一入口 `gemm_a16w8_blockscale_bpreshuffle`，以及 TP4 调优表 |
| `70302984a` | CP4 prefill 的 2 个形状（5120×8192、32768×1280）的调优行 |
| `4c7689ab7` | gfx942 FP4 MQA-logits indexer kernel（来自 PR #7017），缓存编译后的 launch |

sglang，分支 `gfx942-mxfp8-block128`：

| commit | 内容 |
|---|---|
| `d174565bb2` | gfx942 上把 UE8M0 32×32 FP8 linear 转成 128×128 block FP8 |
| `b21c2bfdd0` | decode 大小的 M 走 FlyDSL A16W8 |
| `976b6a40e8` | linear 只调用 aiter 的统一入口 |
| `8484ab5228` | Triton [32, 32] 回退路径：MI300X 调优配置、split-K、分块 1×32 量化 |
