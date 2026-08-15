// Torch binding for the Qwen3-MoE CUTLASS grouped GEMM.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {
constexpr int64_t kNumExperts = 128;
constexpr int64_t kInputSize = 2048;
constexpr int64_t kOutputSize = 768;
}

extern "C" int cutlass_grouped_gemm_launch(
    const void* hidden_states_ptr,
    const void* expert_weights_ptr,
    const int32_t* expert_offsets_ptr,
    void* output_ptr,
    int32_t* problem_sizes_ptr,
    int64_t* pointer_arrays_ptr,
    int64_t* leading_dims_ptr,
    void* stream);

torch::Tensor cutlass_grouped_gemm_op(
    torch::Tensor hidden_states,
    torch::Tensor expert_weights,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      hidden_states.is_cuda(), "hidden_states must be a CUDA tensor");
  TORCH_CHECK(
      hidden_states.dim() == 2,
      "hidden_states must be 2-D [assignments, K]");
  TORCH_CHECK(
      expert_weights.dim() == 3,
      "expert_weights must be 3-D [experts, K, N]");
  TORCH_CHECK(
      expert_offsets.dim() == 1,
      "expert_offsets must be 1-D [experts + 1]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf &&
          expert_weights.scalar_type() == at::kHalf,
      "hidden_states and expert_weights must be float16");
  TORCH_CHECK(
      expert_offsets.scalar_type() == at::kInt,
      "expert_offsets must be int32");
  TORCH_CHECK(
      hidden_states.device() == expert_weights.device() &&
          hidden_states.device() == expert_offsets.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() && expert_weights.is_contiguous() &&
          expert_offsets.is_contiguous(),
      "all inputs must be contiguous");
  TORCH_CHECK(
      expert_weights.size(0) == kNumExperts,
      "CUTLASS grouped GEMM V0 requires 128 experts");
  TORCH_CHECK(
      hidden_states.size(1) == kInputSize &&
          expert_weights.size(1) == kInputSize,
      "CUTLASS grouped GEMM V0 requires K=2048");
  TORCH_CHECK(
      expert_weights.size(2) == kOutputSize,
      "CUTLASS grouped GEMM V0 requires N=768");
  TORCH_CHECK(
      expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must have 129 entries");

  const int64_t assignments = hidden_states.size(0);
  TORCH_CHECK(assignments > 0, "assignments must be positive");
  auto output = torch::empty(
      {assignments, kOutputSize}, hidden_states.options());
  auto int_options = expert_offsets.options();
  auto problem_sizes = torch::empty({kNumExperts, 3}, int_options);
  auto pointer_options = expert_offsets.options().dtype(at::kLong);
  auto pointer_arrays = torch::empty(
      {4, kNumExperts}, pointer_options);
  auto leading_dims = torch::empty(
      {4, kNumExperts}, pointer_options);

  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  const int status = cutlass_grouped_gemm_launch(
      hidden_states.data_ptr(),
      expert_weights.data_ptr(),
      expert_offsets.data_ptr<int32_t>(),
      output.data_ptr(),
      problem_sizes.data_ptr<int32_t>(),
      pointer_arrays.data_ptr<int64_t>(),
      leading_dims.data_ptr<int64_t>(),
      stream);
  TORCH_CHECK(status == 0, "CUTLASS grouped GEMM failed, status=", status);
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "grouped_gemm",
      &cutlass_grouped_gemm_op,
      "Qwen3-MoE expert grouped GEMM (CUDA)");
}
