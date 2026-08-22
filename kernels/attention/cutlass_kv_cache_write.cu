// Qwen3 FP16 paged K/V cache write CuTe V0.
//
// One two-warp CTA owns one token. Each thread copies one aligned 128-bit
// vector from K and V to the flattened cache slot selected by slot_mapping.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kKVHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kWidth = kKVHeads * kHeadDim;
constexpr int kElementsPerThread = 8;
constexpr int kThreads = kWidth / kElementsPerThread;

__global__ void kv_cache_write_kernel(
    const __half* __restrict__ key_ptr,
    const __half* __restrict__ value_ptr,
    __half* __restrict__ key_cache_ptr,
    __half* __restrict__ value_cache_ptr,
    const int32_t* __restrict__ slot_mapping_ptr,
    int64_t tokens,
    int64_t key_token_stride,
    int64_t value_token_stride,
    int64_t cache_capacity) {
  using namespace cute;

  const int64_t token = static_cast<int64_t>(blockIdx.x);
  if (token >= tokens) {
    return;
  }
  const int32_t slot = slot_mapping_ptr[token];
  if (slot < 0) {
    return;
  }

  auto key = make_tensor(
      make_gmem_ptr(key_ptr),
      make_layout(
          make_shape(tokens, int64_t(kWidth)),
          make_stride(key_token_stride, int64_t(1))));
  auto value = make_tensor(
      make_gmem_ptr(value_ptr),
      make_layout(
          make_shape(tokens, int64_t(kWidth)),
          make_stride(value_token_stride, int64_t(1))));
  auto key_cache = make_tensor(
      make_gmem_ptr(key_cache_ptr),
      make_layout(
          make_shape(cache_capacity, int64_t(kWidth)),
          make_stride(int64_t(kWidth), int64_t(1))));
  auto value_cache = make_tensor(
      make_gmem_ptr(value_cache_ptr),
      make_layout(
          make_shape(cache_capacity, int64_t(kWidth)),
          make_stride(int64_t(kWidth), int64_t(1))));

  const int element = threadIdx.x * kElementsPerThread;
  const uint4 key_vector =
      *reinterpret_cast<const uint4*>(&key(token, element));
  const uint4 value_vector =
      *reinterpret_cast<const uint4*>(&value(token, element));
  *reinterpret_cast<uint4*>(&key_cache(int64_t(slot), element)) = key_vector;
  *reinterpret_cast<uint4*>(&value_cache(int64_t(slot), element)) =
      value_vector;
}

}  // namespace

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
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  kv_cache_write_kernel<<<static_cast<unsigned>(tokens), kThreads, 0, stream>>>(
      static_cast<const __half*>(key_ptr),
      static_cast<const __half*>(value_ptr),
      static_cast<__half*>(key_cache_ptr),
      static_cast<__half*>(value_cache_ptr),
      static_cast<const int32_t*>(slot_mapping_ptr),
      tokens,
      key_token_stride,
      value_token_stride,
      cache_capacity);
}
