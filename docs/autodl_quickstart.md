# AutoDL 快速部署指南

这份指南面向按量计费实例：实例开机开始计费，关机结束计费，不按 GPU utilization 计费。目标是把“开机后配置环境”的时间压到最低，把钱花在真实 benchmark 上。

## 推荐流程

1. 本地确认代码已经提交。
2. 在 AutoDL 选择合适镜像和 GPU，优先使用官方 PyTorch/CUDA 镜像。
3. 开机后进入项目目录。
4. 拉取最新代码：

   ```bash
   git pull
   ```

5. 准备环境：

   ```bash
   scripts/autodl_bootstrap.sh
   ```

6. 确认模型和基础推理可用：

   ```bash
   scripts/autodl_smoke_test.sh
   ```

7. 跑正式 GuideLLM streaming benchmark：

   ```bash
   scripts/run_guidellm_streaming_bench.sh \
     --model /root/autodl-tmp/huggingface/Qwen3-0.6B \
     --out-dir guidellm-report \
     --streams 1,2,4 \
     --requests 8 \
     --prompt-tokens 64 \
     --output-tokens 16
   ```

8. 打包结果：

   ```bash
   tar czf guidellm-report.tar.gz guidellm-report
   ```

9. 保存结果或保存镜像。
10. 关机停止计费。

## 路径约定

默认模型路径：

```bash
/root/autodl-tmp/huggingface/Qwen3-0.6B
```

默认 HuggingFace cache：

```bash
/root/autodl-tmp/hf-cache
```

如果模型目录不存在，`scripts/autodl_bootstrap.sh` 只会提示下载命令，不会自动下载。确认磁盘和计费策略后再手动执行：

```bash
HF_HOME=/root/autodl-tmp/hf-cache \
huggingface-cli download Qwen/Qwen3-0.6B \
  --local-dir /root/autodl-tmp/huggingface/Qwen3-0.6B
```

## Benchmark 档位

| 档位 | 用途 | 参数 |
| --- | --- | --- |
| tiny | 连通性验证 | `--streams 1 --requests 2 --prompt-tokens 32 --output-tokens 4` |
| small | 低成本测试 | `--streams 1,2,4 --requests 8 --prompt-tokens 64 --output-tokens 16` |
| medium | A100-40GB 推荐 | `--streams 1,2,4,8,16 --requests 32 --prompt-tokens 128 --output-tokens 64` |
| large | A800/H20 短跑 | `--streams 1,2,4,8,16,32 --requests 64 --prompt-tokens 256 --output-tokens 128` |

示例 medium：

```bash
scripts/run_guidellm_streaming_bench.sh \
  --model /root/autodl-tmp/huggingface/Qwen3-0.6B \
  --out-dir guidellm-report-medium \
  --streams 1,2,4,8,16 \
  --requests 32 \
  --prompt-tokens 128 \
  --output-tokens 64 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 2048 \
  --max-num-seqs 16
```

## 硬件选择

- A100-PCIe-40GB：首选，用于主要开发、serving benchmark 和简历可复现实验。
- A800-80GB-NVLink：用于大显存、更高并发或更长上下文的短跑验证。
- RTX 5090：适合 CUDA/Triton 算子探索和 Blackwell 相关实验，不作为 serving 对标首选。
- H20：适合最终大显存验证，价格更高，不建议作为日常开发卡。

## 计费提醒

- 按量计费看实例开机时间，不看 GPU 是否满载。
- 配环境、下载模型、排查 bug、发呆都会计费。
- 付费数据盘扩容可能独立计费，模型缓存和数据盘大小要提前规划。
- 包日/包周/包月适合确定会长时间连续使用的任务；探索和 benchmark 优先按量。
- 每次跑完 benchmark 后，先保存结果，再关机。

## 故障排查

查看 server 日志：

```bash
tail -100 guidellm-report/server.log
```

查看 GuideLLM 日志：

```bash
tail -100 guidellm-report/guidellm.log
```

重新生成汇总：

```bash
python tools/summarize_guidellm_report.py \
  --json guidellm-report/benchmarks.json \
  --markdown-out guidellm-report/summary.md \
  --csv-out guidellm-report/summary.csv
```

打开 HTML 报告时仍以 `benchmarks.json` 为权威数据源；GuideLLM 0.7.1 的 HTML 展示层可能有前端展示问题，优先看 `summary.md` 和 `summary.csv`。
