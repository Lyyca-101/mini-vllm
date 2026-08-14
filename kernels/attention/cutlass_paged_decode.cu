// CuTe paged GQA decode attention V1a.
//
// Computes one-token decode attention over a paged KV cache:
//
//   query       [B, Hq, D]
//   key/value   [num_blocks, block_size, Hkv, D]
//   block_table [B, max_blocks]
//   output      [B, Hq, D]
//
// V1a maps one warp to one (sequence, query-head) pair. Each lane owns four D
// elements, and warp shuffles replace all per-token CTA barriers while the
// warp streams over the logical context with FP32 online softmax. It
// intentionally does not use tensor-core MMA yet.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <math_constants.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kHeadDim = 128;
constexpr int kWarpSize = 32;
constexpr int kElementsPerThread = kHeadDim / kWarpSize;
constexpr int kThreads = kWarpSize;
constexpr unsigned kFullWarpMask = 0xffffffffu;

static_assert(
    kElementsPerThread * kWarpSize == kHeadDim,
    "head dim must divide evenly across one warp");

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(kFullWarpMask, value, offset);
  }
  return value;
}

__global__ void paged_decode_attention_cutlass_kernel(
    const __half* __restrict__ query_ptr,
    const __half* __restrict__ key_cache_ptr,
    const __half* __restrict__ value_cache_ptr,
    const int32_t* __restrict__ block_tables_ptr,
    const int32_t* __restrict__ context_lens_ptr,
    __half* __restrict__ output_ptr,
    int64_t batch,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t num_blocks,
    int64_t block_size,
    int64_t max_blocks,
    float softmax_scale) {
  using namespace cute;

  const int64_t batch_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t query_head = static_cast<int64_t>(blockIdx.y);
  const int lane = threadIdx.x;
  const int64_t group_size = num_q_heads / num_kv_heads;
  const int64_t kv_head = query_head / group_size;
  const int64_t context_len = context_lens_ptr[batch_idx];

  auto query = make_tensor(
      make_gmem_ptr(query_ptr),
      make_layout(
          make_shape(batch, num_q_heads, int64_t(kHeadDim)),
          make_stride(
              num_q_heads * int64_t(kHeadDim),
              int64_t(kHeadDim),
              int64_t(1))));
  auto key_cache = make_tensor(
      make_gmem_ptr(key_cache_ptr),
      make_layout(
          make_shape(
              num_blocks,
              block_size,
              num_kv_heads,
              int64_t(kHeadDim)),
          make_stride(
              block_size * num_kv_heads * int64_t(kHeadDim),
              num_kv_heads * int64_t(kHeadDim),
              int64_t(kHeadDim),
              int64_t(1))));
  auto value_cache = make_tensor(
      make_gmem_ptr(value_cache_ptr),
      make_layout(
          make_shape(
              num_blocks,
              block_size,
              num_kv_heads,
              int64_t(kHeadDim)),
          make_stride(
              block_size * num_kv_heads * int64_t(kHeadDim),
              num_kv_heads * int64_t(kHeadDim),
              int64_t(kHeadDim),
              int64_t(1))));
  auto block_tables = make_tensor(
      make_gmem_ptr(block_tables_ptr),
      make_layout(
          make_shape(batch, max_blocks),
          make_stride(max_blocks, int64_t(1))));
  auto output = make_tensor(
      make_gmem_ptr(output_ptr),
      make_layout(
          make_shape(batch, num_q_heads, int64_t(kHeadDim)),
          make_stride(
              num_q_heads * int64_t(kHeadDim),
              int64_t(kHeadDim),
              int64_t(1))));

  if (context_len <= 0 || context_len > max_blocks * block_size) {
#pragma unroll
    for (int element = 0; element < kElementsPerThread; ++element) {
      const int dim = lane + element * kWarpSize;
      output(batch_idx, query_head, dim) = __float2half(0.0f);
    }
    return;
  }

  float query_values[kElementsPerThread];
  float output_accumulators[kElementsPerThread];
#pragma unroll
  for (int element = 0; element < kElementsPerThread; ++element) {
    const int dim = lane + element * kWarpSize;
    query_values[element] =
        __half2float(query(batch_idx, query_head, dim));
    output_accumulators[element] = 0.0f;
  }

  float running_max = -CUDART_INF_F;
  float running_sum = 0.0f;
  int64_t logical_block = 0;
  int64_t block_offset = 0;

  for (int64_t token_idx = 0; token_idx < context_len; ++token_idx) {
    int32_t physical_block = 0;
    if (lane == 0) {
      physical_block = block_tables(batch_idx, logical_block);
    }
    physical_block =
        __shfl_sync(kFullWarpMask, physical_block, 0);
    if (physical_block < 0 || physical_block >= num_blocks) {
#pragma unroll
      for (int element = 0; element < kElementsPerThread; ++element) {
        const int dim = lane + element * kWarpSize;
        output(batch_idx, query_head, dim) = __float2half(0.0f);
      }
      return;
    }

    float score_partial = 0.0f;
#pragma unroll
    for (int element = 0; element < kElementsPerThread; ++element) {
      const int dim = lane + element * kWarpSize;
      const float key_value = __half2float(
          key_cache(physical_block, block_offset, kv_head, dim));
      score_partial += query_values[element] * key_value;
    }
    const float score =
        warp_reduce_sum(score_partial) * softmax_scale;

    float alpha = 0.0f;
    float beta = 0.0f;
    if (lane == 0) {
      const float new_max = fmaxf(running_max, score);
      alpha = expf(running_max - new_max);
      beta = expf(score - new_max);
      running_sum = running_sum * alpha + beta;
      running_max = new_max;
    }
    alpha = __shfl_sync(kFullWarpMask, alpha, 0);
    beta = __shfl_sync(kFullWarpMask, beta, 0);

#pragma unroll
    for (int element = 0; element < kElementsPerThread; ++element) {
      const int dim = lane + element * kWarpSize;
      const float value = __half2float(
          value_cache(physical_block, block_offset, kv_head, dim));
      output_accumulators[element] =
          output_accumulators[element] * alpha + beta * value;
    }

    ++block_offset;
    if (block_offset == block_size) {
      block_offset = 0;
      ++logical_block;
    }
  }

  const float denominator =
      __shfl_sync(kFullWarpMask, running_sum, 0);
#pragma unroll
  for (int element = 0; element < kElementsPerThread; ++element) {
    const int dim = lane + element * kWarpSize;
    output(batch_idx, query_head, dim) =
        __float2half(output_accumulators[element] / denominator);
  }
}

}  // namespace

extern "C" void paged_decode_attention_cutlass_launch(
    const void* query_ptr,
    const void* key_cache_ptr,
    const void* value_cache_ptr,
    const int32_t* block_tables_ptr,
    const int32_t* context_lens_ptr,
    void* output_ptr,
    int64_t batch,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t num_blocks,
    int64_t block_size,
    int64_t max_blocks,
    float softmax_scale,
    void* stream) {
  dim3 grid(
      static_cast<unsigned>(batch),
      static_cast<unsigned>(num_q_heads));
  dim3 block(kThreads);
  paged_decode_attention_cutlass_kernel<<<
      grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(query_ptr),
      static_cast<const __half*>(key_cache_ptr),
      static_cast<const __half*>(value_cache_ptr),
      block_tables_ptr,
      context_lens_ptr,
      static_cast<__half*>(output_ptr),
      batch,
      num_q_heads,
      num_kv_heads,
      num_blocks,
      block_size,
      max_blocks,
      softmax_scale);
}
