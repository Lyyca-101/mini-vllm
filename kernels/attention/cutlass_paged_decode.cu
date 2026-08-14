// CuTe paged GQA decode attention V0.
//
// Computes one-token decode attention over a paged KV cache:
//
//   query       [B, Hq, D]
//   key/value   [num_blocks, block_size, Hkv, D]
//   block_table [B, max_blocks]
//   output      [B, Hq, D]
//
// V0 is correctness-first: one CTA handles one (sequence, query-head) pair,
// one thread owns one D element, and the CTA streams over the logical context
// with FP32 online softmax. It intentionally does not use tensor-core MMA yet.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <math_constants.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kHeadDim = 128;
constexpr int kThreads = kHeadDim;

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
  const int dim = threadIdx.x;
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
    output(batch_idx, query_head, dim) = __float2half(0.0f);
    return;
  }

  __shared__ float score_partial[kHeadDim];
  __shared__ float alpha_shared;
  __shared__ float beta_shared;
  __shared__ float denominator_shared;

  const float query_value = __half2float(query(batch_idx, query_head, dim));
  float output_accumulator = 0.0f;
  float running_max = -CUDART_INF_F;
  float running_sum = 0.0f;

  for (int64_t token_idx = 0; token_idx < context_len; ++token_idx) {
    const int64_t logical_block = token_idx / block_size;
    const int64_t block_offset = token_idx % block_size;
    const int32_t physical_block = block_tables(batch_idx, logical_block);
    if (physical_block < 0 || physical_block >= num_blocks) {
      output(batch_idx, query_head, dim) = __float2half(0.0f);
      return;
    }

    const float key_value = __half2float(
        key_cache(physical_block, block_offset, kv_head, dim));
    score_partial[dim] = query_value * key_value;
    __syncthreads();

    for (int stride = kHeadDim / 2; stride > 0; stride >>= 1) {
      if (dim < stride) {
        score_partial[dim] += score_partial[dim + stride];
      }
      __syncthreads();
    }

    if (dim == 0) {
      const float score = score_partial[0] * softmax_scale;
      const float new_max = fmaxf(running_max, score);
      alpha_shared = expf(running_max - new_max);
      beta_shared = expf(score - new_max);
      running_sum = running_sum * alpha_shared + beta_shared;
      running_max = new_max;
    }
    __syncthreads();

    const float value = __half2float(
        value_cache(physical_block, block_offset, kv_head, dim));
    output_accumulator =
        output_accumulator * alpha_shared + beta_shared * value;
  }

  if (dim == 0) {
    denominator_shared = running_sum;
  }
  __syncthreads();

  output(batch_idx, query_head, dim) =
      __float2half(output_accumulator / denominator_shared);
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
