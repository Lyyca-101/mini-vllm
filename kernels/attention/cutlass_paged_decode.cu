// CuTe paged GQA decode attention V1f.
//
// Computes one-token decode attention over a paged KV cache:
//
//   query       [B, Hq, D]
//   key/value   [num_blocks, block_size, Hkv, D]
//   block_table [B, max_blocks]
//   output      [B, Hq, D]
//
// The fallback maps one warp to one (sequence, query-head) pair. For Qwen-style
// GQA with enough CTAs, an 8-warp grouped-direct kernel reuses 32-token K/V
// tiles across the eight query heads sharing one KV head. Both paths use FP32
// online softmax and intentionally do not use tensor-core MMA yet.

#include <cute/tensor.hpp>
#include <cute/arch/copy_sm80.hpp>

#include <cuda_fp16.h>
#include <math_constants.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kHeadDim = 128;
constexpr int kWarpSize = 32;
constexpr int kElementsPerThread = kHeadDim / kWarpSize;
constexpr int kThreads = kWarpSize;
constexpr int kQueryHeadsPerKv = 8;
constexpr int kGroupedThreads = kQueryHeadsPerKv * kWarpSize;
constexpr int kTokensPerTile = 32;
constexpr int kAsyncCopyBytes = 16;
constexpr int kAsyncCopyElements = kAsyncCopyBytes / sizeof(__half);
constexpr int kAsyncCopiesPerToken = kHeadDim / kAsyncCopyElements;
constexpr unsigned kFullWarpMask = 0xffffffffu;

static_assert(
    kElementsPerThread * kWarpSize == kHeadDim,
    "head dim must divide evenly across one warp");
static_assert(
    kHeadDim % kAsyncCopyElements == 0,
    "head dim must divide evenly into async copy vectors");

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

__global__ void paged_decode_attention_grouped_direct_kernel(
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
  const int64_t kv_head = static_cast<int64_t>(blockIdx.y);
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t query_head =
      kv_head * kQueryHeadsPerKv + warp_id;
  const int64_t context_len = context_lens_ptr[batch_idx];

  auto query = make_tensor(
      make_gmem_ptr(query_ptr),
      make_layout(
          make_shape(batch, num_q_heads, int64_t(kHeadDim)),
          make_stride(
              num_q_heads * int64_t(kHeadDim),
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

  __shared__ __align__(16) __half key_shared[kTokensPerTile][kHeadDim];
  __shared__ __align__(16) __half value_shared[kTokensPerTile][kHeadDim];
  __shared__ int32_t physical_blocks[kTokensPerTile];
  __shared__ int32_t block_offsets[kTokensPerTile];
  __shared__ int invalid_block;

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
  if (threadIdx.x == 0) {
    invalid_block = 0;
  }
  __syncthreads();

  for (int64_t tile_begin = 0;
       tile_begin < context_len;
       tile_begin += kTokensPerTile) {
    const int tile_tokens = static_cast<int>(
        min(int64_t(kTokensPerTile), context_len - tile_begin));
    const int tile_copy_vectors =
        tile_tokens * kAsyncCopiesPerToken;

    if (threadIdx.x < tile_tokens) {
      const int64_t token_idx = tile_begin + threadIdx.x;
      const int64_t logical_block = token_idx / block_size;
      const int32_t block_offset = static_cast<int32_t>(
          token_idx % block_size);
      const int32_t physical_block =
          block_tables(batch_idx, logical_block);
      physical_blocks[threadIdx.x] = physical_block;
      block_offsets[threadIdx.x] = block_offset;
      if (physical_block < 0 || physical_block >= num_blocks) {
        atomicExch(&invalid_block, 1);
      }
    }
    __syncthreads();

    if (invalid_block != 0) {
#pragma unroll
      for (int element = 0; element < kElementsPerThread; ++element) {
        const int dim = lane + element * kWarpSize;
        output(batch_idx, query_head, dim) = __float2half(0.0f);
      }
      return;
    }

    for (int vector_idx = threadIdx.x;
         vector_idx < tile_copy_vectors;
         vector_idx += kGroupedThreads) {
      const int token_offset = vector_idx / kAsyncCopiesPerToken;
      const int vector_in_token = vector_idx % kAsyncCopiesPerToken;
      const int dim = vector_in_token * kAsyncCopyElements;
      const int32_t physical_block = physical_blocks[token_offset];
      const int32_t block_offset = block_offsets[token_offset];
      const int64_t cache_offset =
          (((int64_t(physical_block) * block_size + block_offset) *
            num_kv_heads + kv_head) * kHeadDim + dim);
      cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
          *reinterpret_cast<const cute::uint128_t*>(
              key_cache_ptr + cache_offset),
          *reinterpret_cast<cute::uint128_t*>(
              &key_shared[token_offset][dim]));
      cute::SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
          *reinterpret_cast<const cute::uint128_t*>(
              value_cache_ptr + cache_offset),
          *reinterpret_cast<cute::uint128_t*>(
              &value_shared[token_offset][dim]));
    }
    cute::cp_async_fence();
    cute::cp_async_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int token_offset = 0;
         token_offset < tile_tokens;
         ++token_offset) {
      float score_partial = 0.0f;
#pragma unroll
      for (int element = 0; element < kElementsPerThread; ++element) {
        const int dim = lane + element * kWarpSize;
        score_partial += query_values[element] *
            __half2float(key_shared[token_offset][dim]);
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
        output_accumulators[element] =
            output_accumulators[element] * alpha +
            beta * __half2float(value_shared[token_offset][dim]);
      }
    }
    __syncthreads();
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
  const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
  const bool use_grouped_gqa =
      num_q_heads == num_kv_heads * kQueryHeadsPerKv &&
      batch * num_kv_heads >= 4;
  if (use_grouped_gqa) {
    dim3 grouped_grid(
        static_cast<unsigned>(batch),
        static_cast<unsigned>(num_kv_heads));
    dim3 grouped_block(kGroupedThreads);
    paged_decode_attention_grouped_direct_kernel<<<
        grouped_grid, grouped_block, 0, cuda_stream>>>(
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
  } else {
    dim3 grid(
        static_cast<unsigned>(batch),
        static_cast<unsigned>(num_q_heads));
    dim3 block(kThreads);
    paged_decode_attention_cutlass_kernel<<<
        grid, block, 0, cuda_stream>>>(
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
}
