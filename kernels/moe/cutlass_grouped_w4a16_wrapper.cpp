// Torch binding for the Qwen3-MoE grouped CuTe W4A16 kernel.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/pybind11.h>

#include <cstdint>

namespace {
constexpr int64_t kNumExperts = 128;
constexpr int64_t kInputSize = 2048;
constexpr int64_t kDownInputSize = 768;
constexpr int64_t kDownOutputSize = 2048;
constexpr int64_t kDownGroups = 6;
constexpr int64_t kOutputSize = 768;
constexpr int64_t kGroups = 16;
constexpr int64_t kGroupSize = 128;

void validate_gate_up_weight_set(
    const torch::Tensor& qweight,
    const torch::Tensor& qzeros,
    const torch::Tensor& scales,
    const torch::Tensor& g_idx,
    const torch::Tensor& hidden_states,
    const char* name) {
  TORCH_CHECK(
      qweight.is_cuda() && qzeros.is_cuda() && scales.is_cuda() &&
          g_idx.is_cuda(),
      name, " weights must be CUDA tensors");
  TORCH_CHECK(
      qweight.scalar_type() == at::kInt &&
          qzeros.scalar_type() == at::kInt &&
          scales.scalar_type() == at::kHalf &&
          g_idx.scalar_type() == at::kInt,
      name, " requires int32 qweight/qzeros/g_idx and float16 scales");
  TORCH_CHECK(
      qweight.device() == hidden_states.device() &&
          qzeros.device() == hidden_states.device() &&
          scales.device() == hidden_states.device() &&
          g_idx.device() == hidden_states.device(),
      name, " weights must be on the hidden_states CUDA device");
  TORCH_CHECK(
      qweight.is_contiguous() && qzeros.is_contiguous() &&
          scales.is_contiguous() && g_idx.is_contiguous(),
      name, " weights must be contiguous");
  TORCH_CHECK(
      qweight.dim() == 3 &&
          qweight.size(0) == kNumExperts &&
          qweight.size(1) == kInputSize / 8 &&
          qweight.size(2) == kOutputSize,
      name, " qweight must have shape [128, 256, 768]");
  TORCH_CHECK(
      qzeros.dim() == 3 &&
          qzeros.size(0) == kNumExperts &&
          qzeros.size(1) == kGroups &&
          qzeros.size(2) == kOutputSize / 8,
      name, " qzeros must have shape [128, 16, 96]");
  TORCH_CHECK(
      scales.dim() == 3 &&
          scales.size(0) == kNumExperts &&
          scales.size(1) == kGroups &&
          scales.size(2) == kOutputSize,
      name, " scales must have shape [128, 16, 768]");
  TORCH_CHECK(
      g_idx.dim() == 2 &&
          g_idx.size(0) == kNumExperts &&
          g_idx.size(1) == kInputSize,
      name, " g_idx must have shape [128, 2048]");
}

}  // namespace

extern "C" void cutlass_grouped_w4a16_launch(
    const void* hidden_states_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const int32_t* g_idx_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr);

extern "C" void cutlass_grouped_w4a16_indexed_launch(
    const void* hidden_states_ptr,
    const int32_t* token_indices_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const int32_t* g_idx_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr);

extern "C" void cutlass_grouped_w4a16_down_launch(
    const void* hidden_states_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const int32_t* g_idx_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr);

extern "C" void cutlass_grouped_w4a16_gate_up_swiglu_staged_launch(
    const void* hidden_states_ptr,
    const int32_t* gate_qweight_ptr,
    const int32_t* gate_qzeros_ptr,
    const void* gate_scales_ptr,
    const int32_t* up_qweight_ptr,
    const int32_t* up_qzeros_ptr,
    const void* up_scales_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* gate_output_ptr,
    float* up_output_ptr,
    void* output_ptr,
    int64_t assignments,
    void* stream_ptr);

extern "C" void cutlass_grouped_w4a16_gate_up_swiglu_launch(
    const void* hidden_states_ptr,
    const int32_t* gate_qweight_ptr,
    const int32_t* gate_qzeros_ptr,
    const void* gate_scales_ptr,
    const int32_t* up_qweight_ptr,
    const int32_t* up_qzeros_ptr,
    const void* up_scales_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    void* output_ptr,
    int64_t assignments,
    void* stream_ptr);

extern "C" void cutlass_moe_swiglu_launch(
    const float* gate_ptr,
    const float* up_ptr,
    void* output_ptr,
    int64_t elements,
    void* stream_ptr);

extern "C" void cutlass_grouped_w4a16_predequantized_launch(
    const void* hidden_states_ptr,
    const void* predequantized_weight_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr);

extern "C" void cutlass_grouped_w4a16_dense_launch(
    const void* hidden_states_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    float* output_ptr,
    float* partials_ptr,
    int64_t assignments,
    int64_t input_size,
    int64_t output_size,
    int64_t splits,
    void* stream_ptr);

namespace {

bool dense_shape_supported(int64_t input_size, int64_t output_size) {
  return (input_size == kInputSize && output_size == 4096) ||
      (input_size == kInputSize && output_size == 512) ||
      (input_size == 4096 && output_size == kDownOutputSize);
}

}  // namespace

torch::Tensor cutlass_grouped_w4a16_op(
    torch::Tensor hidden_states,
    torch::Tensor qweight,
    torch::Tensor qzeros,
    torch::Tensor scales,
    torch::Tensor g_idx,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      hidden_states.is_cuda(), "hidden_states must be a CUDA tensor");
  TORCH_CHECK(
      hidden_states.dim() == 2,
      "hidden_states must be 2-D [assignments, K]");
  TORCH_CHECK(
      qweight.dim() == 3 && qzeros.dim() == 3 && scales.dim() == 3,
      "qweight, qzeros, and scales must be 3-D expert tensors");
  TORCH_CHECK(g_idx.dim() == 2, "g_idx must be 2-D [experts, K]");
  TORCH_CHECK(
      expert_offsets.dim() == 1,
      "expert_offsets must be 1-D [experts + 1]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf,
      "hidden_states must be float16");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "qweight must be int32");
  TORCH_CHECK(qzeros.scalar_type() == at::kInt, "qzeros must be int32");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "scales must be float16");
  TORCH_CHECK(g_idx.scalar_type() == at::kInt, "g_idx must be int32");
  TORCH_CHECK(
      expert_offsets.scalar_type() == at::kInt,
      "expert_offsets must be int32");
  TORCH_CHECK(
      hidden_states.device() == qweight.device() &&
          hidden_states.device() == qzeros.device() &&
          hidden_states.device() == scales.device() &&
          hidden_states.device() == g_idx.device() &&
          hidden_states.device() == expert_offsets.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() && qweight.is_contiguous() &&
          qzeros.is_contiguous() && scales.is_contiguous() &&
          g_idx.is_contiguous() && expert_offsets.is_contiguous(),
      "all inputs must be contiguous");

  TORCH_CHECK(
      hidden_states.size(1) == kInputSize,
      "grouped W4A16 V3 requires hidden K=2048");
  TORCH_CHECK(
      qweight.size(0) == kNumExperts &&
          qweight.size(1) == kInputSize / 8 &&
          qweight.size(2) == kOutputSize,
      "qweight must have shape [128, 256, 768]");
  TORCH_CHECK(
      qzeros.size(0) == kNumExperts &&
          qzeros.size(1) == kGroups &&
          qzeros.size(2) == kOutputSize / 8,
      "qzeros must have shape [128, 16, 96]");
  TORCH_CHECK(
      scales.size(0) == kNumExperts &&
          scales.size(1) == kGroups &&
          scales.size(2) == kOutputSize,
      "scales must have shape [128, 16, 768]");
  TORCH_CHECK(
      g_idx.size(0) == kNumExperts && g_idx.size(1) == kInputSize,
      "g_idx must have shape [128, 2048]");
  TORCH_CHECK(
      expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must have 129 entries");

  const int64_t assignments = hidden_states.size(0);
  TORCH_CHECK(assignments > 0, "assignments must be positive");
  auto output = torch::empty(
      {assignments, kOutputSize},
      hidden_states.options().dtype(at::kFloat));
  auto expert_tile_offsets = torch::empty(
      {kNumExperts + 1}, expert_offsets.options());
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_grouped_w4a16_launch(
      hidden_states.data_ptr(),
      qweight.data_ptr<int32_t>(),
      qzeros.data_ptr<int32_t>(),
      scales.data_ptr(),
      g_idx.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      expert_tile_offsets.data_ptr<int32_t>(),
      output.data_ptr<float>(),
      assignments,
      stream);
  return output;
}

torch::Tensor cutlass_grouped_w4a16_indexed_op(
    torch::Tensor hidden_states,
    torch::Tensor token_indices,
    torch::Tensor qweight,
    torch::Tensor qzeros,
    torch::Tensor scales,
    torch::Tensor g_idx,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      hidden_states.is_cuda() && token_indices.is_cuda() &&
          qweight.is_cuda() && qzeros.is_cuda() && scales.is_cuda() &&
          g_idx.is_cuda() && expert_offsets.is_cuda(),
      "all inputs must be CUDA tensors");
  TORCH_CHECK(
      hidden_states.dim() == 2,
      "hidden_states must be 2-D [tokens, K]");
  TORCH_CHECK(
      token_indices.dim() == 1,
      "token_indices must be 1-D [assignments]");
  TORCH_CHECK(
      qweight.dim() == 3 && qzeros.dim() == 3 && scales.dim() == 3,
      "qweight, qzeros, and scales must be 3-D expert tensors");
  TORCH_CHECK(g_idx.dim() == 2, "g_idx must be 2-D [experts, K]");
  TORCH_CHECK(
      expert_offsets.dim() == 1,
      "expert_offsets must be 1-D [experts + 1]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf,
      "hidden_states must be float16");
  TORCH_CHECK(
      token_indices.scalar_type() == at::kInt,
      "token_indices must be int32");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "qweight must be int32");
  TORCH_CHECK(qzeros.scalar_type() == at::kInt, "qzeros must be int32");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "scales must be float16");
  TORCH_CHECK(g_idx.scalar_type() == at::kInt, "g_idx must be int32");
  TORCH_CHECK(
      expert_offsets.scalar_type() == at::kInt,
      "expert_offsets must be int32");
  TORCH_CHECK(
      hidden_states.device() == token_indices.device() &&
          hidden_states.device() == qweight.device() &&
          hidden_states.device() == qzeros.device() &&
          hidden_states.device() == scales.device() &&
          hidden_states.device() == g_idx.device() &&
          hidden_states.device() == expert_offsets.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() && token_indices.is_contiguous() &&
          qweight.is_contiguous() && qzeros.is_contiguous() &&
          scales.is_contiguous() && g_idx.is_contiguous() &&
          expert_offsets.is_contiguous(),
      "all inputs must be contiguous");

  TORCH_CHECK(
      hidden_states.size(0) > 0 && hidden_states.size(1) == kInputSize,
      "indexed grouped W4A16 requires hidden shape [T, 2048]");
  TORCH_CHECK(
      qweight.size(0) == kNumExperts &&
          qweight.size(1) == kInputSize / 8 &&
          qweight.size(2) == kOutputSize,
      "qweight must have shape [128, 256, 768]");
  TORCH_CHECK(
      qzeros.size(0) == kNumExperts &&
          qzeros.size(1) == kGroups &&
          qzeros.size(2) == kOutputSize / 8,
      "qzeros must have shape [128, 16, 96]");
  TORCH_CHECK(
      scales.size(0) == kNumExperts &&
          scales.size(1) == kGroups &&
          scales.size(2) == kOutputSize,
      "scales must have shape [128, 16, 768]");
  TORCH_CHECK(
      g_idx.size(0) == kNumExperts && g_idx.size(1) == kInputSize,
      "g_idx must have shape [128, 2048]");
  TORCH_CHECK(
      expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must have 129 entries");

  const int64_t assignments = token_indices.numel();
  TORCH_CHECK(assignments > 0, "assignments must be positive");
  auto output = torch::empty(
      {assignments, kOutputSize},
      hidden_states.options().dtype(at::kFloat));
  auto expert_tile_offsets = torch::empty(
      {kNumExperts + 1}, expert_offsets.options());
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_grouped_w4a16_indexed_launch(
      hidden_states.data_ptr(),
      token_indices.data_ptr<int32_t>(),
      qweight.data_ptr<int32_t>(),
      qzeros.data_ptr<int32_t>(),
      scales.data_ptr(),
      g_idx.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      expert_tile_offsets.data_ptr<int32_t>(),
      output.data_ptr<float>(),
      assignments,
      stream);
  return output;
}

torch::Tensor cutlass_grouped_w4a16_down_op(
    torch::Tensor hidden_states,
    torch::Tensor qweight,
    torch::Tensor qzeros,
    torch::Tensor scales,
    torch::Tensor g_idx,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      hidden_states.is_cuda(), "hidden_states must be a CUDA tensor");
  TORCH_CHECK(
      hidden_states.dim() == 2,
      "hidden_states must be 2-D [assignments, K]");
  TORCH_CHECK(
      qweight.dim() == 3 && qzeros.dim() == 3 && scales.dim() == 3,
      "qweight, qzeros, and scales must be 3-D expert tensors");
  TORCH_CHECK(g_idx.dim() == 2, "g_idx must be 2-D [experts, K]");
  TORCH_CHECK(
      expert_offsets.dim() == 1,
      "expert_offsets must be 1-D [experts + 1]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf,
      "hidden_states must be float16");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "qweight must be int32");
  TORCH_CHECK(qzeros.scalar_type() == at::kInt, "qzeros must be int32");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "scales must be float16");
  TORCH_CHECK(g_idx.scalar_type() == at::kInt, "g_idx must be int32");
  TORCH_CHECK(
      expert_offsets.scalar_type() == at::kInt,
      "expert_offsets must be int32");
  TORCH_CHECK(
      hidden_states.device() == qweight.device() &&
          hidden_states.device() == qzeros.device() &&
          hidden_states.device() == scales.device() &&
          hidden_states.device() == g_idx.device() &&
          hidden_states.device() == expert_offsets.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() && qweight.is_contiguous() &&
          qzeros.is_contiguous() && scales.is_contiguous() &&
          g_idx.is_contiguous() && expert_offsets.is_contiguous(),
      "all inputs must be contiguous");

  TORCH_CHECK(
      hidden_states.size(1) == kDownInputSize,
      "grouped W4A16 down requires hidden K=768");
  TORCH_CHECK(
      qweight.size(0) == kNumExperts &&
          qweight.size(1) == kDownInputSize / 8 &&
          qweight.size(2) == kDownOutputSize,
      "qweight must have shape [128, 96, 2048]");
  TORCH_CHECK(
      qzeros.size(0) == kNumExperts &&
          qzeros.size(1) == kDownGroups &&
          qzeros.size(2) == kDownOutputSize / 8,
      "qzeros must have shape [128, 6, 256]");
  TORCH_CHECK(
      scales.size(0) == kNumExperts &&
          scales.size(1) == kDownGroups &&
          scales.size(2) == kDownOutputSize,
      "scales must have shape [128, 6, 2048]");
  TORCH_CHECK(
      g_idx.size(0) == kNumExperts &&
          g_idx.size(1) == kDownInputSize,
      "g_idx must have shape [128, 768]");
  TORCH_CHECK(
      expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must have 129 entries");

  const int64_t assignments = hidden_states.size(0);
  TORCH_CHECK(assignments > 0, "assignments must be positive");
  // The down epilogue stores FP16 directly (round-to-nearest of the fp32
  // accumulator, bit-identical to the .to(half) the model used to issue).
  auto output = torch::empty(
      {assignments, kDownOutputSize},
      hidden_states.options().dtype(at::kHalf));
  auto expert_tile_offsets = torch::empty(
      {kNumExperts + 1}, expert_offsets.options());
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_grouped_w4a16_down_launch(
      hidden_states.data_ptr(),
      qweight.data_ptr<int32_t>(),
      qzeros.data_ptr<int32_t>(),
      scales.data_ptr(),
      g_idx.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      expert_tile_offsets.data_ptr<int32_t>(),
      static_cast<float*>(output.data_ptr()),
      assignments,
      stream);
  return output;
}

torch::Tensor cutlass_grouped_w4a16_gate_up_swiglu_staged_op(
    torch::Tensor hidden_states,
    torch::Tensor gate_qweight,
    torch::Tensor gate_qzeros,
    torch::Tensor gate_scales,
    torch::Tensor gate_g_idx,
    torch::Tensor up_qweight,
    torch::Tensor up_qzeros,
    torch::Tensor up_scales,
    torch::Tensor up_g_idx,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      hidden_states.is_cuda() && hidden_states.dim() == 2 &&
          hidden_states.size(0) > 0 &&
          hidden_states.size(1) == kInputSize,
      "staged gate/up SwiGLU requires CUDA hidden shape "
      "[assignments, 2048]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf &&
          hidden_states.is_contiguous(),
      "hidden_states must be contiguous float16");
  TORCH_CHECK(
      expert_offsets.is_cuda() &&
          expert_offsets.device() == hidden_states.device() &&
          expert_offsets.scalar_type() == at::kInt &&
          expert_offsets.is_contiguous() &&
          expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must be contiguous CUDA int32 with 129 entries");
  validate_gate_up_weight_set(
      gate_qweight, gate_qzeros, gate_scales, gate_g_idx,
      hidden_states, "gate");
  validate_gate_up_weight_set(
      up_qweight, up_qzeros, up_scales, up_g_idx,
      hidden_states, "up");

  const int64_t assignments = hidden_states.size(0);
  auto float_options = hidden_states.options().dtype(at::kFloat);
  auto gate_output = torch::empty(
      {assignments, kOutputSize}, float_options);
  auto up_output = torch::empty(
      {assignments, kOutputSize}, float_options);
  auto output = torch::empty(
      {assignments, kOutputSize}, hidden_states.options());
  auto expert_tile_offsets = torch::empty(
      {kNumExperts + 1}, expert_offsets.options());
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_grouped_w4a16_gate_up_swiglu_staged_launch(
      hidden_states.data_ptr(),
      gate_qweight.data_ptr<int32_t>(),
      gate_qzeros.data_ptr<int32_t>(),
      gate_scales.data_ptr(),
      up_qweight.data_ptr<int32_t>(),
      up_qzeros.data_ptr<int32_t>(),
      up_scales.data_ptr(),
      expert_offsets.data_ptr<int32_t>(),
      expert_tile_offsets.data_ptr<int32_t>(),
      gate_output.data_ptr<float>(),
      up_output.data_ptr<float>(),
      output.data_ptr(),
      assignments,
      stream);
  return output;
}

torch::Tensor cutlass_grouped_w4a16_gate_up_swiglu_op(
    torch::Tensor hidden_states,
    torch::Tensor gate_qweight,
    torch::Tensor gate_qzeros,
    torch::Tensor gate_scales,
    torch::Tensor gate_g_idx,
    torch::Tensor up_qweight,
    torch::Tensor up_qzeros,
    torch::Tensor up_scales,
    torch::Tensor up_g_idx,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      hidden_states.is_cuda(), "hidden_states must be a CUDA tensor");
  TORCH_CHECK(
      hidden_states.dim() == 2 && hidden_states.size(0) > 0 &&
          hidden_states.size(1) == kInputSize,
      "fused gate/up SwiGLU requires hidden shape [assignments, 2048]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf,
      "hidden_states must be float16");
  TORCH_CHECK(
      hidden_states.is_contiguous(), "hidden_states must be contiguous");
  TORCH_CHECK(
      expert_offsets.is_cuda() &&
          expert_offsets.device() == hidden_states.device(),
      "expert_offsets must be on the hidden_states CUDA device");
  TORCH_CHECK(
      expert_offsets.scalar_type() == at::kInt &&
          expert_offsets.is_contiguous() &&
          expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must be contiguous int32 with 129 entries");
  validate_gate_up_weight_set(
      gate_qweight, gate_qzeros, gate_scales, gate_g_idx,
      hidden_states, "gate");
  validate_gate_up_weight_set(
      up_qweight, up_qzeros, up_scales, up_g_idx,
      hidden_states, "up");

  const int64_t assignments = hidden_states.size(0);
  auto output = torch::empty(
      {assignments, kOutputSize}, hidden_states.options());
  auto expert_tile_offsets = torch::empty(
      {kNumExperts + 1}, expert_offsets.options());
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_grouped_w4a16_gate_up_swiglu_launch(
      hidden_states.data_ptr(),
      gate_qweight.data_ptr<int32_t>(),
      gate_qzeros.data_ptr<int32_t>(),
      gate_scales.data_ptr(),
      up_qweight.data_ptr<int32_t>(),
      up_qzeros.data_ptr<int32_t>(),
      up_scales.data_ptr(),
      expert_offsets.data_ptr<int32_t>(),
      expert_tile_offsets.data_ptr<int32_t>(),
      output.data_ptr(),
      assignments,
      stream);
  return output;
}

torch::Tensor cutlass_moe_swiglu_op(
    torch::Tensor gate,
    torch::Tensor up) {
  TORCH_CHECK(gate.is_cuda() && up.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(
      gate.dim() == 2 && up.dim() == 2,
      "gate and up must be 2-D [assignments, 768]");
  TORCH_CHECK(
      gate.sizes() == up.sizes(),
      "gate and up must have the same shape");
  TORCH_CHECK(
      gate.size(1) == kOutputSize,
      "SwiGLU requires gate/up N=768");
  TORCH_CHECK(
      gate.scalar_type() == at::kFloat &&
          up.scalar_type() == at::kFloat,
      "gate and up must be float32");
  TORCH_CHECK(
      gate.device() == up.device(),
      "gate and up must be on the same CUDA device");
  TORCH_CHECK(
      gate.is_contiguous() && up.is_contiguous(),
      "gate and up must be contiguous");

  const int64_t elements = gate.numel();
  TORCH_CHECK(elements > 0, "gate and up must be non-empty");
  TORCH_CHECK(
      elements % 4 == 0,
      "SwiGLU element count must be divisible by four");
  auto output = torch::empty(
      gate.sizes(), gate.options().dtype(at::kHalf));
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_moe_swiglu_launch(
      gate.data_ptr<float>(),
      up.data_ptr<float>(),
      output.data_ptr(),
      elements,
      stream);
  return output;
}

torch::Tensor cutlass_grouped_w4a16_predequantized_op(
    torch::Tensor hidden_states,
    torch::Tensor predequantized_weights,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      hidden_states.is_cuda() && predequantized_weights.is_cuda() &&
          expert_offsets.is_cuda(),
      "all inputs must be CUDA tensors");
  TORCH_CHECK(
      hidden_states.dim() == 2,
      "hidden_states must be 2-D [assignments, K]");
  TORCH_CHECK(
      predequantized_weights.dim() == 3,
      "predequantized_weights must be 3-D [experts, N, K]");
  TORCH_CHECK(
      expert_offsets.dim() == 1,
      "expert_offsets must be 1-D [experts + 1]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf &&
          predequantized_weights.scalar_type() == at::kHalf,
      "hidden_states and predequantized_weights must be float16");
  TORCH_CHECK(
      expert_offsets.scalar_type() == at::kInt,
      "expert_offsets must be int32");
  TORCH_CHECK(
      hidden_states.device() == predequantized_weights.device() &&
          hidden_states.device() == expert_offsets.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() &&
          predequantized_weights.is_contiguous() &&
          expert_offsets.is_contiguous(),
      "all inputs must be contiguous");
  TORCH_CHECK(
      hidden_states.size(1) == kInputSize,
      "pre-dequantized ablation requires hidden K=2048");
  TORCH_CHECK(
      predequantized_weights.size(0) == kNumExperts &&
          predequantized_weights.size(1) == kOutputSize &&
          predequantized_weights.size(2) == kInputSize,
      "predequantized_weights must have shape [128, 768, 2048]");
  TORCH_CHECK(
      expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must have 129 entries");

  const int64_t assignments = hidden_states.size(0);
  TORCH_CHECK(assignments > 0, "assignments must be positive");
  auto output = torch::empty(
      {assignments, kOutputSize},
      hidden_states.options().dtype(at::kFloat));
  auto expert_tile_offsets = torch::empty(
      {kNumExperts + 1}, expert_offsets.options());
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_grouped_w4a16_predequantized_launch(
      hidden_states.data_ptr(),
      predequantized_weights.data_ptr(),
      expert_offsets.data_ptr<int32_t>(),
      expert_tile_offsets.data_ptr<int32_t>(),
      output.data_ptr<float>(),
      assignments,
      stream);
  return output;
}

torch::Tensor cutlass_grouped_w4a16_dense_op(
    torch::Tensor hidden_states,
    torch::Tensor qweight,
    torch::Tensor qzeros,
    torch::Tensor scales,
    torch::Tensor g_idx,
    int64_t splits) {
  TORCH_CHECK(
      hidden_states.is_cuda(), "hidden_states must be a CUDA tensor");
  TORCH_CHECK(
      hidden_states.dim() == 2,
      "hidden_states must be 2-D [M, K]");
  TORCH_CHECK(
      qweight.dim() == 2 && qzeros.dim() == 2 && scales.dim() == 2,
      "qweight, qzeros, and scales must be 2-D dense tensors");
  TORCH_CHECK(g_idx.dim() == 1, "g_idx must be 1-D [K]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf,
      "hidden_states must be float16");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "qweight must be int32");
  TORCH_CHECK(qzeros.scalar_type() == at::kInt, "qzeros must be int32");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "scales must be float16");
  TORCH_CHECK(g_idx.scalar_type() == at::kInt, "g_idx must be int32");
  TORCH_CHECK(
      hidden_states.device() == qweight.device() &&
          hidden_states.device() == qzeros.device() &&
          hidden_states.device() == scales.device() &&
          hidden_states.device() == g_idx.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() && qweight.is_contiguous() &&
          qzeros.is_contiguous() && scales.is_contiguous() &&
          g_idx.is_contiguous(),
      "all inputs must be contiguous");

  const int64_t assignments = hidden_states.size(0);
  const int64_t input_size = hidden_states.size(1);
  const int64_t output_size = qweight.size(1);
  const int64_t groups = input_size / kGroupSize;
  TORCH_CHECK(assignments > 0, "M must be positive");
  TORCH_CHECK(
      dense_shape_supported(input_size, output_size),
      "dense grouped W4A16 supports (K=2048, N=4096), (K=2048, N=512), "
      "and (K=4096, N=2048) attention projections, got K=",
      input_size, ", N=", output_size);
  TORCH_CHECK(
      qweight.size(0) == input_size / 8,
      "qweight must have shape [K/8, N]");
  TORCH_CHECK(
      qzeros.size(0) == groups && qzeros.size(1) == output_size / 8,
      "qzeros must have shape [K/128, N/8]");
  TORCH_CHECK(
      scales.size(0) == groups && scales.size(1) == output_size,
      "scales must have shape [K/128, N]");
  TORCH_CHECK(g_idx.numel() == input_size, "g_idx must have K entries");
  TORCH_CHECK(splits >= 1, "splits must be >= 1");

  // The dense epilogue stores FP16 directly (round-to-nearest of the FP32
  // accumulator, bit-identical to the .to(half) the model used to issue).
  auto output = torch::empty(
      {assignments, output_size},
      hidden_states.options().dtype(at::kHalf));
  // With splits > 1 each K split accumulates into its own plane and the
  // deterministic reduction kernel sums them; aliased to the output when
  // splits == 1 so no buffer is wasted on the unsplit path.
  auto partials =
      splits > 1
          ? torch::empty(
                 {splits, assignments, output_size},
                 hidden_states.options().dtype(at::kFloat))
          : output;
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_grouped_w4a16_dense_launch(
      hidden_states.data_ptr(),
      qweight.data_ptr<int32_t>(),
      qzeros.data_ptr<int32_t>(),
      scales.data_ptr(),
      static_cast<float*>(output.data_ptr()),
      // Aliased to the (half) output when splits == 1; only the split path
      // dereferences it, so the type-punned pointer is never read.
      static_cast<float*>(partials.data_ptr()),
      assignments,
      input_size,
      output_size,
      splits,
      stream);
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "grouped_w4a16",
      &cutlass_grouped_w4a16_op,
      "Qwen3-MoE grouped CuTe W4A16 GEMM (CUDA)");
  module.def(
      "grouped_w4a16_indexed",
      &cutlass_grouped_w4a16_indexed_op,
      "Qwen3-MoE indexed grouped CuTe W4A16 GEMM (CUDA)");
  module.def(
      "grouped_w4a16_down",
      &cutlass_grouped_w4a16_down_op,
      "Qwen3-MoE grouped CuTe W4A16 down projection (CUDA)");
  module.def(
      "grouped_w4a16_dense",
      &cutlass_grouped_w4a16_dense_op,
      "Dense CuTe W4A16 GEMM on the grouped kernel (CUDA)");
  module.def(
      "grouped_w4a16_predequantized",
      &cutlass_grouped_w4a16_predequantized_op,
      "Qwen3-MoE grouped pre-dequantized ablation (CUDA)");
  module.def(
      "grouped_w4a16_gate_up_swiglu_staged",
      &cutlass_grouped_w4a16_gate_up_swiglu_staged_op,
      "Qwen3-MoE staged grouped W4A16 gate/up + SwiGLU (CUDA)");
  module.def(
      "grouped_w4a16_gate_up_swiglu",
      &cutlass_grouped_w4a16_gate_up_swiglu_op,
      "Qwen3-MoE fused grouped W4A16 gate/up + SwiGLU (CUDA)");
  module.def(
      "moe_swiglu",
      &cutlass_moe_swiglu_op,
      "Qwen3-MoE FP32 gate/up to FP16 SwiGLU (CUDA)");
}
