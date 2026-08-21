# Qwen3 RMSNorm PyTorch Baseline

## 目标与契约

本基线为 Decoder Block 的下一个独立 kernel 固定 correctness oracle 和性能下界。
覆盖 Qwen3 的两类 RMSNorm：

- hidden RMSNorm：`H=2048`，每层 input/post-attention norm，支持 fused residual
  add。
- Q/K RMSNorm：`H=128`，用于每个 Q/K head，不带 residual。

输入、weight、输出与 residual 使用 FP16；residual add、平方和与 reciprocal RMS
使用 FP32。fused 路径返回原 dtype residual sum 和 normalized output。

## 环境与方法

- benchmark base commit：`571f6a5880a2190fa2955b5826e6fc1990fcd53f`
- benchmark worktree：dirty（reference、benchmark 和本文档尚未提交）
- GPU：NVIDIA A800 80GB PCIe
- PyTorch：2.5.1+cu124
- CUDA runtime：12.4
- warmup：50
- samples：200 CUDA Event measurements
- epsilon：`1e-6`

```bash
env OMP_NUM_THREADS=1 /root/miniconda3/bin/python -B \
  benchmarks/kernel_bench/bench_rms_norm.py \
  --warmup-iters 50 \
  --bench-iters 200 \
  --json-out docs/kernel_notes/results/rms_norm_pytorch_a800.json
```

输入生成、首次 `torch.compile`、独立 FP32 oracle 和 correctness comparison 位于
计时区间外。计时区间包含 eager 或 compiled 路径的 kernel launch 和输出 allocation。

## A800 P50

| Tokens | H | eager RMS | compiled RMS | eager add+RMS | compiled add+RMS |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.079872 | 0.058368 | 0.104448 | 0.060416 |
| 1 | 2048 | 0.080896 | 0.058368 | 0.107520 | 0.060416 |
| 4 | 128 | 0.080896 | 0.063488 | 0.106496 | 0.067584 |
| 4 | 2048 | 0.082944 | 0.064512 | 0.109568 | 0.068608 |
| 16 | 128 | 0.081920 | 0.063488 | 0.108544 | 0.066560 |
| 16 | 2048 | 0.081920 | 0.063488 | 0.108544 | 0.066560 |
| 128 | 128 | 0.081920 | 0.063488 | 0.108544 | 0.067584 |
| 128 | 2048 | 0.081920 | 0.063488 | 0.107520 | 0.067584 |
| 512 | 128 | 0.081920 | 0.063488 | 0.107520 | 0.066560 |
| 512 | 2048 | 0.081920 | 0.063488 | 0.106496 | 0.067584 |
| 2048 | 128 | 0.082944 | 0.063488 | 0.108544 | 0.067584 |
| 2048 | 2048 | 0.135168 | 0.063488 | 0.209920 | 0.067584 |

原始 48-case 结果保存在
`docs/kernel_notes/results/rms_norm_pytorch_a800.json`。eager reference 相对独立
oracle 的误差为 0；compiled 最大绝对误差为 `0.0078125`，最大 mean absolute
error 为 `0.000132157`，residual 输出 bitwise 一致。

## 结论

### 已测事实

- compiled RMS P50 为 `0.058368--0.064512 ms`。
- compiled add+RMS P50 为 `0.060416--0.068608 ms`。
- `T=2048,H=2048` 的 compiled RMS/add+RMS 分别为
  `0.063488/0.067584 ms`，显著优于 eager 的 `0.135168/0.209920 ms`。
- CPU reference 与 CLI/schema tests 共 12/12 通过。

### 推断与下一步

当前 `torch.compile` 已把数学表达式融合成强基线，优化空间小于 eager 数据所暗示
的范围。小/中 shape 延迟仍基本平坦，推测 launch overhead 占比较高；没有 NCU
counters，因此该分类是基于延迟曲线的推断。下一步实现单 CTA-per-row CUDA/CuTe
V0：warp shuffle 完成 FP32 reduction，向量化加载 FP16，并在 add_rms 路径一次
写出 residual 和 normalized output；性能必须与 compiled phase 比较。
