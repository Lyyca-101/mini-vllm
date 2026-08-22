// Torch binding for Qwen3 FP16 paged K/V cache write CuTe V0.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <vector>

extern "C" void cutlass_kv_cache_write_launch(
    const void* key_ptr,
    const void* value_ptr,
    void* key_cache_ptr,
    void* value_cache_ptr,
    const void* slot_mapping_ptr,
    int64_t tokens,
    int64_t key_token_stride,
    int64_t value_token_stride,
    int64_t cache_capacity,
    void* stream_ptr);

namespace {

constexpr int64_t kKVHeads = 4;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kWidth = kKVHeads * kHeadDim;
constexpr int64_t kVectorElements = 8;

void validate_input_tensor(
    const torch::Tensor& tensor,
    const char* name,
    int64_t tokens) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(
      tensor.dim() == 3
          && tensor.size(0) == tokens
          && tensor.size(1) == kKVHeads
          && tensor.size(2) == kHeadDim,
      name,
      " must have shape [T, 4, 128]");
  TORCH_CHECK(tensor.scalar_type() == at::kHalf, name, " must use float16");
  TORCH_CHECK(
      tensor.stride(2) == 1 && tensor.stride(1) == kHeadDim,
      name,
      " must be contiguous within each head");
  TORCH_CHECK(
      tensor.stride(0) >= kWidth,
      name,
      " token stride must not overlap rows");
  TORCH_CHECK(
      tensor.stride(0) % kVectorElements == 0,
      name,
      " token stride must preserve 16-byte alignment");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
      name,
      " data pointer must be 16-byte aligned");
}

void validate_cache_tensor(
    const torch::Tensor& tensor,
    const char* name,
    int64_t blocks,
    int64_t block_size) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(
      tensor.dim() == 4
          && tensor.size(0) == blocks
          && tensor.size(1) == block_size
          && tensor.size(2) == kKVHeads
          && tensor.size(3) == kHeadDim,
      name,
      " must have shape [blocks, block_size, 4, 128]");
  TORCH_CHECK(tensor.scalar_type() == at::kHalf, name, " must use float16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
      name,
      " data pointer must be 16-byte aligned");
}

}  // namespace

std::vector<torch::Tensor> cutlass_kv_cache_write_op(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor slot_mapping) {
  TORCH_CHECK(key.dim() == 3, "key must be 3-D [T, 4, 128]");
  TORCH_CHECK(key.size(0) > 0, "key must have at least one token");
  const int64_t tokens = key.size(0);
  validate_input_tensor(key, "key", tokens);
  validate_input_tensor(value, "value", tokens);
  TORCH_CHECK(key.device() == value.device(), "key and value device mismatch");

  TORCH_CHECK(
      key_cache.dim() == 4,
      "key_cache must be 4-D [blocks, block_size, 4, 128]");
  TORCH_CHECK(
      key_cache.size(0) > 0 && key_cache.size(1) > 0,
      "cache block dimensions must be positive");
  const int64_t blocks = key_cache.size(0);
  const int64_t block_size = key_cache.size(1);
  validate_cache_tensor(key_cache, "key_cache", blocks, block_size);
  validate_cache_tensor(value_cache, "value_cache", blocks, block_size);

  TORCH_CHECK(
      slot_mapping.is_cuda(),
      "slot_mapping must be a CUDA tensor");
  TORCH_CHECK(
      slot_mapping.dim() == 1 && slot_mapping.size(0) == tokens,
      "slot_mapping must be 1-D with one entry per token");
  TORCH_CHECK(
      slot_mapping.scalar_type() == at::kInt,
      "slot_mapping must use int32");
  TORCH_CHECK(
      slot_mapping.is_contiguous(),
      "slot_mapping must be contiguous");
  TORCH_CHECK(
      key.device() == key_cache.device()
          && key.device() == value_cache.device()
          && key.device() == slot_mapping.device(),
      "all inputs must be on the same CUDA device");

  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_kv_cache_write_launch(
      key.data_ptr(),
      value.data_ptr(),
      key_cache.data_ptr(),
      value_cache.data_ptr(),
      slot_mapping.data_ptr(),
      tokens,
      key.stride(0),
      value.stride(0),
      blocks * block_size,
      stream);
  return {key_cache, value_cache};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "cutlass_kv_cache_write",
      &cutlass_kv_cache_write_op,
      "Qwen3 FP16 paged K/V cache write via CuTe (CUDA)");
}
