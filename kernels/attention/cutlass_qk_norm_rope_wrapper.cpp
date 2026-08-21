// Torch binding for Qwen3 FP16 fused Q/K RMSNorm + RoPE V0.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void cutlass_qk_norm_rope_launch(
    const void* query_ptr,
    const void* key_ptr,
    const void* query_weight_ptr,
    const void* key_weight_ptr,
    const void* positions_ptr,
    const void* cos_sin_cache_ptr,
    void* query_output_ptr,
    void* key_output_ptr,
    int64_t tokens,
    int64_t query_token_stride,
    int64_t key_token_stride,
    int64_t max_position,
    float eps,
    void* stream_ptr);

namespace {

constexpr int64_t kQueryHeads = 32;
constexpr int64_t kKeyHeads = 4;
constexpr int64_t kHeadDim = 128;

void validate_head_tensor(
    const torch::Tensor& tensor,
    const char* name,
    int64_t expected_heads) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.dim() == 3, name, " must be 3-D [T, H, D]");
  TORCH_CHECK(tensor.size(0) > 0, name, " must have at least one token");
  TORCH_CHECK(
      tensor.size(1) == expected_heads && tensor.size(2) == kHeadDim,
      name,
      " must have shape [T, ",
      expected_heads,
      ", 128]");
  TORCH_CHECK(
      tensor.scalar_type() == at::kHalf,
      name,
      " must use float16");
  TORCH_CHECK(
      tensor.stride(2) == 1 && tensor.stride(1) == kHeadDim,
      name,
      " must be contiguous within each head");
  TORCH_CHECK(
      tensor.stride(0) >= expected_heads * kHeadDim,
      name,
      " token stride must not overlap rows");
}

}  // namespace

std::vector<torch::Tensor> cutlass_qk_norm_rope_op(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor query_weight,
    torch::Tensor key_weight,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    double eps) {
  validate_head_tensor(query, "query", kQueryHeads);
  validate_head_tensor(key, "key", kKeyHeads);
  TORCH_CHECK(
      query.size(0) == key.size(0),
      "query and key must have the same token count");
  TORCH_CHECK(
      query.device() == key.device(),
      "query and key must be on the same CUDA device");

  for (const auto& item : {
           std::pair<const torch::Tensor*, const char*>(&query_weight, "query_weight"),
           std::pair<const torch::Tensor*, const char*>(&key_weight, "key_weight")}) {
    const auto& weight = *item.first;
    const char* name = item.second;
    TORCH_CHECK(weight.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(
        weight.dim() == 1 && weight.numel() == kHeadDim,
        name,
        " must have shape [128]");
    TORCH_CHECK(weight.scalar_type() == at::kHalf, name, " must use float16");
    TORCH_CHECK(weight.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        weight.device() == query.device(),
        name,
        " must be on the query CUDA device");
  }

  TORCH_CHECK(positions.is_cuda(), "positions must be a CUDA tensor");
  TORCH_CHECK(
      positions.dim() == 1 && positions.size(0) == query.size(0),
      "positions must be 1-D with one entry per token");
  TORCH_CHECK(
      positions.scalar_type() == at::kLong,
      "positions must use int64");
  TORCH_CHECK(positions.is_contiguous(), "positions must be contiguous");
  TORCH_CHECK(
      positions.device() == query.device(),
      "positions must be on the query CUDA device");

  TORCH_CHECK(
      cos_sin_cache.is_cuda(),
      "cos_sin_cache must be a CUDA tensor");
  TORCH_CHECK(
      cos_sin_cache.dim() == 3
          && cos_sin_cache.size(0) > 0
          && cos_sin_cache.size(1) == 1
          && cos_sin_cache.size(2) == kHeadDim,
      "cos_sin_cache must have shape [max_position, 1, 128]");
  TORCH_CHECK(
      cos_sin_cache.scalar_type() == at::kFloat,
      "cos_sin_cache must use float32");
  TORCH_CHECK(
      cos_sin_cache.is_contiguous(),
      "cos_sin_cache must be contiguous");
  TORCH_CHECK(
      cos_sin_cache.device() == query.device(),
      "cos_sin_cache must be on the query CUDA device");
  TORCH_CHECK(
      std::isfinite(eps) && eps > 0.0,
      "eps must be finite and positive");

  auto query_output = torch::empty(query.sizes(), query.options());
  auto key_output = torch::empty(key.sizes(), key.options());
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_qk_norm_rope_launch(
      query.data_ptr(),
      key.data_ptr(),
      query_weight.data_ptr(),
      key_weight.data_ptr(),
      positions.data_ptr(),
      cos_sin_cache.data_ptr(),
      query_output.data_ptr(),
      key_output.data_ptr(),
      query.size(0),
      query.stride(0),
      key.stride(0),
      cos_sin_cache.size(0),
      static_cast<float>(eps),
      stream);
  return {query_output, key_output};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "cutlass_qk_norm_rope",
      &cutlass_qk_norm_rope_op,
      "Qwen3 FP16 fused Q/K RMSNorm + RoPE via CuTe (CUDA)");
}
