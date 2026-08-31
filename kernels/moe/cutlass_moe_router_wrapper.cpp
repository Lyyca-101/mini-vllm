// Torch binding for the Qwen3-MoE CUTLASS Router V1.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <vector>

namespace {
constexpr int64_t kHiddenSize = 2048;
constexpr int64_t kNumExperts = 128;
constexpr int64_t kTopK = 8;
}  // namespace

extern "C" int cutlass_moe_router_split_max_tokens();

extern "C" int cutlass_moe_router_launch(
    const void* hidden_states_ptr,
    const void* router_weight_ptr,
    void* router_logits_ptr,
    void* router_weights_ptr,
    int32_t* expert_ids_ptr,
    float* router_partials_ptr,
    int64_t num_tokens,
    void* stream_ptr);

extern "C" int cutlass_moe_router_gemm_launch(
    const void* hidden_states_ptr,
    const void* router_weight_ptr,
    void* router_logits_ptr,
    int64_t num_tokens,
    void* stream_ptr);

extern "C" int cutlass_moe_router_topk_launch(
    void* router_logits_ptr,
    void* router_weights_ptr,
    int32_t* expert_ids_ptr,
    const void* router_partials_ptr,
    int split_count,
    int64_t num_tokens,
    void* stream_ptr);

namespace {

void validate_gemm_inputs(
    const torch::Tensor& hidden_states,
    const torch::Tensor& router_weight) {
  TORCH_CHECK(
      hidden_states.is_cuda() && router_weight.is_cuda(),
      "hidden_states and router_weight must be CUDA tensors");
  TORCH_CHECK(
      hidden_states.dim() == 2,
      "hidden_states must be 2-D [T, 2048]");
  TORCH_CHECK(
      router_weight.dim() == 2,
      "router_weight must be 2-D [128, 2048]");
  TORCH_CHECK(
      hidden_states.scalar_type() == at::kHalf &&
          router_weight.scalar_type() == at::kHalf,
      "CUTLASS Router V1 requires float16 inputs");
  TORCH_CHECK(
      hidden_states.device() == router_weight.device(),
      "hidden_states and router_weight must be on the same CUDA device");
  TORCH_CHECK(
      hidden_states.is_contiguous() && router_weight.is_contiguous(),
      "hidden_states and router_weight must be contiguous");
  TORCH_CHECK(
      hidden_states.size(0) > 0,
      "hidden_states must contain at least one token");
  TORCH_CHECK(
      hidden_states.size(1) == kHiddenSize,
      "CUTLASS Router V1 requires hidden H=2048");
  TORCH_CHECK(
      router_weight.size(0) == kNumExperts &&
          router_weight.size(1) == kHiddenSize,
      "router_weight must have shape [128, 2048]");
}

void validate_logits(const torch::Tensor& router_logits) {
  TORCH_CHECK(router_logits.is_cuda(), "router_logits must be CUDA");
  TORCH_CHECK(
      router_logits.dim() == 2 &&
          router_logits.size(0) > 0 &&
          router_logits.size(1) == kNumExperts,
      "router_logits must have shape [T, 128] with T > 0");
  TORCH_CHECK(
      router_logits.scalar_type() == at::kHalf,
      "CUTLASS Router V1 requires float16 logits");
  TORCH_CHECK(
      router_logits.is_contiguous(),
      "router_logits must be contiguous");
}

void* current_stream() {
  return static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
}

}  // namespace

torch::Tensor cutlass_moe_router_gemm_op(
    torch::Tensor hidden_states,
    torch::Tensor router_weight) {
  validate_gemm_inputs(hidden_states, router_weight);
  auto router_logits = torch::empty(
      {hidden_states.size(0), kNumExperts}, hidden_states.options());
  const int status = cutlass_moe_router_gemm_launch(
      hidden_states.data_ptr(),
      router_weight.data_ptr(),
      router_logits.data_ptr(),
      hidden_states.size(0),
      current_stream());
  TORCH_CHECK(status == 0, "CUTLASS Router GEMM failed, status=", status);
  return router_logits;
}

std::vector<torch::Tensor> cutlass_moe_router_topk_op(
    torch::Tensor router_logits) {
  validate_logits(router_logits);
  const int64_t num_tokens = router_logits.size(0);
  auto router_weights = torch::empty(
      {num_tokens, kTopK}, router_logits.options());
  auto expert_ids = torch::empty(
      {num_tokens, kTopK}, router_logits.options().dtype(at::kInt));
  const int status = cutlass_moe_router_topk_launch(
      router_logits.data_ptr(),
      router_weights.data_ptr(),
      expert_ids.data_ptr<int32_t>(),
      nullptr,
      0,
      num_tokens,
      current_stream());
  TORCH_CHECK(status == 0, "CUTLASS Router top-k failed, status=", status);
  return {router_weights, expert_ids};
}

std::vector<torch::Tensor> cutlass_moe_router_op(
    torch::Tensor hidden_states,
    torch::Tensor router_weight) {
  validate_gemm_inputs(hidden_states, router_weight);
  const int64_t num_tokens = hidden_states.size(0);
  auto router_logits = torch::empty(
      {num_tokens, kNumExperts}, hidden_states.options());
  auto router_weights = torch::empty(
      {num_tokens, kTopK}, hidden_states.options());
  auto expert_ids = torch::empty(
      {num_tokens, kTopK}, hidden_states.options().dtype(at::kInt));
  // Decode (T <= split max) runs the split-K GEMM whose partials the top-k
  // stage sums; aliased to the logits when unused so nothing extra is
  // allocated. The threshold matches the kernel-side env-overridable gate.
  constexpr int64_t kRouterSplitCount = 8;
  const bool split_path =
      num_tokens <= cutlass_moe_router_split_max_tokens();
  auto router_partials =
      split_path
          ? torch::empty(
                 {kRouterSplitCount, num_tokens, kNumExperts},
                 hidden_states.options().dtype(at::kFloat))
          : router_logits;

  const int status = cutlass_moe_router_launch(
      hidden_states.data_ptr(),
      router_weight.data_ptr(),
      router_logits.data_ptr(),
      router_weights.data_ptr(),
      expert_ids.data_ptr<int32_t>(),
      static_cast<float*>(router_partials.data_ptr()),
      num_tokens,
      current_stream());
  TORCH_CHECK(status == 0, "CUTLASS Router V1 failed, status=", status);
  return {router_logits, router_weights, expert_ids};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "moe_router_gemm",
      &cutlass_moe_router_gemm_op,
      "Qwen3-MoE CUTLASS Router GEMM V1 (CUDA)");
  module.def(
      "moe_router_topk",
      &cutlass_moe_router_topk_op,
      "Qwen3-MoE CUDA Router warp top-k V1");
  module.def(
      "moe_router",
      &cutlass_moe_router_op,
      "Qwen3-MoE CUTLASS Router V1 (CUDA)");
}
