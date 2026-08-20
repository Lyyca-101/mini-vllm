# Kernel Notes

该目录记录 kernel baseline、正确性结果、硬件/软件环境、复现命令和
profiling 结论。性能数字只有在输入 shape、GPU 和测量方法完整记录时才可引用。

当前 notes：

- `moe_dispatch_baseline.md`：Qwen3-MoE dispatch/combine correctness contract。
- `moe_combine_cutlass_v0.md`：PyTorch kernel-only baseline 与 CuTe combine V0。
- `moe_dispatch_cutlass_v0.md`：stable CuTe dispatch V0 分阶段 A800 结果。
- `moe_grouped_gemm_cutlass_v0.md`：单 expert projection grouped GEMM A800 结果。
- `moe_grouped_w4a16_cutlass_v0.md`：grouped GPTQ W4A16 A800 结果。
- `moe_grouped_w4a16_cutlass_v1.md`：Tensor Core 与 packed dequant 优化的
  grouped GPTQ W4A16 A800 对照结果。
- `moe_grouped_w4a16_cutlass_v2.md`：单 stage cp.async activation/dequant
  overlap 的 A800 对照结果。
- `moe_grouped_w4a16_predequant_ablation.md`：同一 CuTe MMA 路径下 fused
  INT4 与预反量化 FP16 weight staging 的 A800 消融。
- `moe_grouped_w4a16_down_cutlass_v0.md`：Expert Down Projection
  `K=768,N=2048` 的正确性与 A800 基线。
- `moe_expert_compute_cutlass_v0.md`：完整 gate/up、SwiGLU、down Expert
  Compute 的分阶段 A800 基线。
- `moe_router_cutlass_design.md`：Router reference、top-k correctness
  contract、A800 PyTorch baseline 与 CUDA/CuTe V0 接口设计。
