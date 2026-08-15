// Torch binding for the Qwen3-MoE CuTe combine kernel.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {
constexpr int64_t kHiddenSize = 2048;
constexpr int64_t kTopK = 8;
}

extern "C" void cutlass_moe_combine_launch(
    const void* expert_outputs_ptr,
    const int32_t* route_positions_ptr,
    const float* router_weights_ptr,
    void* output_ptr,
    int64_t num_tokens,
    void* stream);

torch::Tensor cutlass_moe_combine_op(
    torch::Tensor expert_outputs,
    torch::Tensor route_positions,
    torch::Tensor router_weights) {
  TORCH_CHECK(
      expert_outputs.is_cuda(),
      "expert_outputs must be a CUDA tensor");
  TORCH_CHECK(
      expert_outputs.dim() == 2,
      "expert_outputs must be 2-D [T * top_k, H]");
  TORCH_CHECK(
      route_positions.dim() == 2 && router_weights.dim() == 2,
      "route_positions and router_weights must be 2-D [T, top_k]");
  TORCH_CHECK(
      route_positions.sizes() == router_weights.sizes(),
      "route_positions and router_weights must have the same shape");
  TORCH_CHECK(
      expert_outputs.scalar_type() == at::kHalf,
      "expert_outputs must be float16");
  TORCH_CHECK(
      route_positions.scalar_type() == at::kInt,
      "route_positions must be int32");
  TORCH_CHECK(
      router_weights.scalar_type() == at::kFloat,
      "router_weights must be float32");
  TORCH_CHECK(
      expert_outputs.device() == route_positions.device() &&
          expert_outputs.device() == router_weights.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      expert_outputs.is_contiguous() && route_positions.is_contiguous() &&
          router_weights.is_contiguous(),
      "all inputs must be contiguous");

  const int64_t num_tokens = route_positions.size(0);
  TORCH_CHECK(num_tokens > 0, "num_tokens must be positive");
  TORCH_CHECK(
      route_positions.size(1) == kTopK,
      "CuTe combine V0 requires top_k=8");
  TORCH_CHECK(
      expert_outputs.size(0) == num_tokens * kTopK,
      "expert_outputs rows must equal T * top_k");
  TORCH_CHECK(
      expert_outputs.size(1) == kHiddenSize,
      "CuTe combine V0 requires hidden_size=2048");

  auto output = torch::empty(
      {num_tokens, kHiddenSize}, expert_outputs.options());
  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  cutlass_moe_combine_launch(
      expert_outputs.data_ptr(),
      route_positions.data_ptr<int32_t>(),
      router_weights.data_ptr<float>(),
      output.data_ptr(),
      num_tokens,
      stream);
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "cutlass_moe_combine",
      &cutlass_moe_combine_op,
      "Qwen3-MoE route combine via CuTe (CUDA)");
}
