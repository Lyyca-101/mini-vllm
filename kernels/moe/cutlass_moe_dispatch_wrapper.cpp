// Torch bindings for the Qwen3-MoE CuTe dispatch pipeline.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <vector>

namespace {
constexpr int64_t kHiddenSize = 2048;
constexpr int64_t kNumExperts = 128;
constexpr int64_t kTopK = 8;
constexpr int64_t kAssignmentsPerBlock = 256;
}

extern "C" void cutlass_moe_histogram_launch(
    const int32_t* expert_ids_ptr,
    int32_t* block_counts_ptr,
    int64_t assignments,
    int64_t assignment_blocks,
    void* stream);

extern "C" void cutlass_moe_prefix_launch(
    const int32_t* block_counts_ptr,
    int32_t* block_offsets_ptr,
    int32_t* expert_offsets_ptr,
    int64_t assignment_blocks,
    void* stream);

extern "C" void cutlass_moe_scatter_launch(
    const void* hidden_states_ptr,
    const int32_t* expert_ids_ptr,
    const void* router_weights_ptr,
    const int32_t* block_offsets_ptr,
    const int32_t* expert_offsets_ptr,
    void* dispatched_hidden_ptr,
    int32_t* sorted_expert_ids_ptr,
    int32_t* token_indices_ptr,
    int32_t* route_indices_ptr,
    int32_t* route_positions_ptr,
    void* sorted_router_weights_ptr,
    bool copy_hidden_states,
    bool router_weights_fp16,
    int64_t assignments,
    int64_t assignment_blocks,
    void* stream);

torch::Tensor cutlass_moe_histogram_op(torch::Tensor expert_ids) {
  TORCH_CHECK(expert_ids.is_cuda(), "expert_ids must be a CUDA tensor");
  TORCH_CHECK(
      expert_ids.dim() == 2, "expert_ids must be 2-D [T, top_k]");
  TORCH_CHECK(
      expert_ids.scalar_type() == at::kInt, "expert_ids must be int32");
  TORCH_CHECK(expert_ids.is_contiguous(), "expert_ids must be contiguous");
  TORCH_CHECK(expert_ids.size(0) > 0, "num_tokens must be positive");
  TORCH_CHECK(
      expert_ids.size(1) == kTopK,
      "CuTe dispatch V1 requires top_k=8");

  const int64_t assignments = expert_ids.numel();
  const int64_t assignment_blocks =
      (assignments + kAssignmentsPerBlock - 1) / kAssignmentsPerBlock;
  auto block_counts = torch::empty(
      {assignment_blocks, kNumExperts}, expert_ids.options());
  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  cutlass_moe_histogram_launch(
      expert_ids.data_ptr<int32_t>(),
      block_counts.data_ptr<int32_t>(),
      assignments,
      assignment_blocks,
      stream);
  return block_counts;
}

std::vector<torch::Tensor> cutlass_moe_prefix_op(
    torch::Tensor block_counts) {
  TORCH_CHECK(block_counts.is_cuda(), "block_counts must be a CUDA tensor");
  TORCH_CHECK(
      block_counts.dim() == 2,
      "block_counts must be 2-D [assignment_blocks, experts]");
  TORCH_CHECK(
      block_counts.scalar_type() == at::kInt,
      "block_counts must be int32");
  TORCH_CHECK(
      block_counts.is_contiguous(), "block_counts must be contiguous");
  TORCH_CHECK(
      block_counts.size(0) > 0, "assignment_blocks must be positive");
  TORCH_CHECK(
      block_counts.size(1) == kNumExperts,
      "CuTe dispatch V1 requires 128 experts");

  auto block_offsets = torch::empty_like(block_counts);
  auto expert_offsets = torch::empty(
      {kNumExperts + 1}, block_counts.options());
  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  cutlass_moe_prefix_launch(
      block_counts.data_ptr<int32_t>(),
      block_offsets.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      block_counts.size(0),
      stream);
  return {block_offsets, expert_offsets};
}

std::vector<torch::Tensor> cutlass_moe_scatter_op(
    torch::Tensor hidden_states,
    torch::Tensor expert_ids,
    torch::Tensor router_weights,
    torch::Tensor block_offsets,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(hidden_states.is_cuda(), "hidden_states must be a CUDA tensor");
  TORCH_CHECK(
      hidden_states.dim() == 2, "hidden_states must be 2-D [T, H]");
  TORCH_CHECK(
      expert_ids.dim() == 2 && router_weights.dim() == 2,
      "expert_ids and router_weights must be 2-D [T, top_k]");
  TORCH_CHECK(
      expert_ids.sizes() == router_weights.sizes(),
      "expert_ids and router_weights must have the same shape");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf,
      "hidden_states must be float16");
  TORCH_CHECK(
      expert_ids.scalar_type() == at::kInt, "expert_ids must be int32");
  TORCH_CHECK(
      router_weights.scalar_type() == at::kHalf ||
          router_weights.scalar_type() == at::kFloat,
      "router_weights must be float16 or float32");
  TORCH_CHECK(
      block_offsets.scalar_type() == at::kInt &&
          expert_offsets.scalar_type() == at::kInt,
      "offset tensors must be int32");
  TORCH_CHECK(
      hidden_states.device() == expert_ids.device() &&
          hidden_states.device() == router_weights.device() &&
          hidden_states.device() == block_offsets.device() &&
          hidden_states.device() == expert_offsets.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() && expert_ids.is_contiguous() &&
          router_weights.is_contiguous() && block_offsets.is_contiguous() &&
          expert_offsets.is_contiguous(),
      "all inputs must be contiguous");

  const int64_t num_tokens = hidden_states.size(0);
  const int64_t assignments = expert_ids.numel();
  const int64_t assignment_blocks =
      (assignments + kAssignmentsPerBlock - 1) / kAssignmentsPerBlock;
  TORCH_CHECK(num_tokens > 0, "num_tokens must be positive");
  TORCH_CHECK(
      hidden_states.size(1) == kHiddenSize,
      "CuTe dispatch V1 requires hidden_size=2048");
  TORCH_CHECK(
      expert_ids.size(0) == num_tokens && expert_ids.size(1) == kTopK,
      "routing shape must be [T, 8]");
  TORCH_CHECK(
      block_offsets.sizes() ==
          torch::IntArrayRef({assignment_blocks, kNumExperts}),
      "block_offsets has the wrong shape");
  TORCH_CHECK(
      expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must have 129 entries");

  auto dispatched_hidden = torch::empty(
      {assignments, kHiddenSize}, hidden_states.options());
  auto int_options = expert_ids.options();
  auto sorted_expert_ids = torch::empty({assignments}, int_options);
  auto token_indices = torch::empty({assignments}, int_options);
  auto route_indices = torch::empty({assignments}, int_options);
  auto route_positions = torch::empty(expert_ids.sizes(), int_options);
  auto sorted_router_weights = torch::empty(
      {assignments}, router_weights.options());

  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  cutlass_moe_scatter_launch(
      hidden_states.data_ptr(),
      expert_ids.data_ptr<int32_t>(),
      router_weights.data_ptr(),
      block_offsets.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      dispatched_hidden.data_ptr(),
      sorted_expert_ids.data_ptr<int32_t>(),
      token_indices.data_ptr<int32_t>(),
      route_indices.data_ptr<int32_t>(),
      route_positions.data_ptr<int32_t>(),
      sorted_router_weights.data_ptr(),
      true,
      router_weights.scalar_type() == at::kHalf,
      assignments,
      assignment_blocks,
      stream);
  return {
      dispatched_hidden,
      sorted_expert_ids,
      token_indices,
      route_indices,
      route_positions,
      sorted_router_weights,
  };
}

std::vector<torch::Tensor> cutlass_moe_route_metadata_op(
    torch::Tensor expert_ids,
    torch::Tensor router_weights,
    torch::Tensor block_offsets,
    torch::Tensor expert_offsets) {
  TORCH_CHECK(
      expert_ids.is_cuda() && router_weights.is_cuda() &&
          block_offsets.is_cuda() && expert_offsets.is_cuda(),
      "all inputs must be CUDA tensors");
  TORCH_CHECK(
      expert_ids.dim() == 2 && router_weights.dim() == 2,
      "expert_ids and router_weights must be 2-D [T, top_k]");
  TORCH_CHECK(
      expert_ids.sizes() == router_weights.sizes(),
      "expert_ids and router_weights must have the same shape");
  TORCH_CHECK(
      expert_ids.scalar_type() == at::kInt, "expert_ids must be int32");
  TORCH_CHECK(
      router_weights.scalar_type() == at::kHalf ||
          router_weights.scalar_type() == at::kFloat,
      "router_weights must be float16 or float32");
  TORCH_CHECK(
      block_offsets.scalar_type() == at::kInt &&
          expert_offsets.scalar_type() == at::kInt,
      "offset tensors must be int32");
  TORCH_CHECK(
      expert_ids.device() == router_weights.device() &&
          expert_ids.device() == block_offsets.device() &&
          expert_ids.device() == expert_offsets.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      expert_ids.is_contiguous() && router_weights.is_contiguous() &&
          block_offsets.is_contiguous() && expert_offsets.is_contiguous(),
      "all inputs must be contiguous");

  const int64_t assignments = expert_ids.numel();
  const int64_t assignment_blocks =
      (assignments + kAssignmentsPerBlock - 1) / kAssignmentsPerBlock;
  TORCH_CHECK(expert_ids.size(0) > 0, "num_tokens must be positive");
  TORCH_CHECK(
      expert_ids.size(1) == kTopK,
      "CuTe indexed dispatch requires top_k=8");
  TORCH_CHECK(
      block_offsets.sizes() ==
          torch::IntArrayRef({assignment_blocks, kNumExperts}),
      "block_offsets has the wrong shape");
  TORCH_CHECK(
      expert_offsets.numel() == kNumExperts + 1,
      "expert_offsets must have 129 entries");

  auto int_options = expert_ids.options();
  auto sorted_expert_ids = torch::empty({assignments}, int_options);
  auto token_indices = torch::empty({assignments}, int_options);
  auto route_indices = torch::empty({assignments}, int_options);
  auto route_positions = torch::empty(expert_ids.sizes(), int_options);
  auto sorted_router_weights = torch::empty(
      {assignments}, router_weights.options());

  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  cutlass_moe_scatter_launch(
      nullptr,
      expert_ids.data_ptr<int32_t>(),
      router_weights.data_ptr(),
      block_offsets.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      nullptr,
      sorted_expert_ids.data_ptr<int32_t>(),
      token_indices.data_ptr<int32_t>(),
      route_indices.data_ptr<int32_t>(),
      route_positions.data_ptr<int32_t>(),
      sorted_router_weights.data_ptr(),
      false,
      router_weights.scalar_type() == at::kHalf,
      assignments,
      assignment_blocks,
      stream);
  return {
      sorted_expert_ids,
      token_indices,
      route_indices,
      route_positions,
      sorted_router_weights,
  };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("histogram", &cutlass_moe_histogram_op, "MoE block histogram");
  module.def("prefix", &cutlass_moe_prefix_op, "MoE block/expert prefix");
  module.def("scatter", &cutlass_moe_scatter_op, "Stable MoE route scatter");
  module.def(
      "route_metadata",
      &cutlass_moe_route_metadata_op,
      "Stable MoE route metadata without hidden-state scatter");
}
