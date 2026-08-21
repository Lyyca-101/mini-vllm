// Qwen3 FP16 fused Q/K RMSNorm + rotate-half RoPE V0.
//
// One 128-thread CTA owns one query or key head row. CuTe tensor views retain
// the original token stride, so Q/K can be read directly from QKV split views.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kQueryHeads = 32;
constexpr int kKeyHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kHalfDim = kHeadDim / 2;
constexpr int kThreads = kHeadDim;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__global__ void qk_norm_rope_kernel(
    const __half* __restrict__ query_ptr,
    const __half* __restrict__ key_ptr,
    const __half* __restrict__ query_weight_ptr,
    const __half* __restrict__ key_weight_ptr,
    const int64_t* __restrict__ positions_ptr,
    const float* __restrict__ cos_sin_cache_ptr,
    __half* __restrict__ query_output_ptr,
    __half* __restrict__ key_output_ptr,
    int64_t tokens,
    int64_t query_token_stride,
    int64_t key_token_stride,
    int64_t max_position,
    float eps) {
  using namespace cute;

  const int64_t combined_row = static_cast<int64_t>(blockIdx.x);
  const int64_t token = combined_row / (kQueryHeads + kKeyHeads);
  if (token >= tokens) {
    return;
  }
  const int combined_head =
      static_cast<int>(combined_row % (kQueryHeads + kKeyHeads));
  const bool is_query = combined_head < kQueryHeads;
  const int head = is_query ? combined_head : combined_head - kQueryHeads;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;

  auto query = make_tensor(
      make_gmem_ptr(query_ptr),
      make_layout(
          make_shape(tokens, int64_t(kQueryHeads), int64_t(kHeadDim)),
          make_stride(
              query_token_stride, int64_t(kHeadDim), int64_t(1))));
  auto key = make_tensor(
      make_gmem_ptr(key_ptr),
      make_layout(
          make_shape(tokens, int64_t(kKeyHeads), int64_t(kHeadDim)),
          make_stride(key_token_stride, int64_t(kHeadDim), int64_t(1))));
  auto query_weight = make_tensor(
      make_gmem_ptr(query_weight_ptr),
      make_layout(make_shape(int64_t(kHeadDim))));
  auto key_weight = make_tensor(
      make_gmem_ptr(key_weight_ptr),
      make_layout(make_shape(int64_t(kHeadDim))));
  auto cache = make_tensor(
      make_gmem_ptr(cos_sin_cache_ptr),
      make_layout(
          make_shape(max_position, int64_t(kHeadDim)),
          make_stride(int64_t(kHeadDim), int64_t(1))));
  auto query_output = make_tensor(
      make_gmem_ptr(query_output_ptr),
      make_layout(
          make_shape(tokens, int64_t(kQueryHeads), int64_t(kHeadDim)),
          make_stride(
              int64_t(kQueryHeads * kHeadDim),
              int64_t(kHeadDim),
              int64_t(1))));
  auto key_output = make_tensor(
      make_gmem_ptr(key_output_ptr),
      make_layout(
          make_shape(tokens, int64_t(kKeyHeads), int64_t(kHeadDim)),
          make_stride(
              int64_t(kKeyHeads * kHeadDim),
              int64_t(kHeadDim),
              int64_t(1))));

  const __half input_half =
      is_query ? query(token, head, tid) : key(token, head, tid);
  const float input = __half2float(input_half);
  float square_sum = input * input;
  square_sum = warp_sum(square_sum);

  __shared__ float warp_sums[kWarps];
  __shared__ float inverse_rms;
  __shared__ __half normalized[kHeadDim];
  if (lane == 0) {
    warp_sums[warp] = square_sum;
  }
  __syncthreads();

  if (warp == 0) {
    float block_sum = lane < kWarps ? warp_sums[lane] : 0.0f;
    block_sum = warp_sum(block_sum);
    if (lane == 0) {
      inverse_rms = rsqrtf(block_sum / float(kHeadDim) + eps);
    }
  }
  __syncthreads();

  const __half weight =
      is_query ? query_weight(tid) : key_weight(tid);
  normalized[tid] = __hmul(__float2half_rn(input * inverse_rms), weight);
  __syncthreads();

  const int rotary_index = tid < kHalfDim ? tid : tid - kHalfDim;
  const float cos = cache(positions_ptr[token], rotary_index);
  const float sin = cache(positions_ptr[token], rotary_index + kHalfDim);
  const float first = __half2float(normalized[rotary_index]);
  const float second = __half2float(normalized[rotary_index + kHalfDim]);
  const float rotated = tid < kHalfDim
      ? first * cos - second * sin
      : second * cos + first * sin;
  const __half output = __float2half_rn(rotated);
  if (is_query) {
    query_output(token, head, tid) = output;
  } else {
    key_output(token, head, tid) = output;
  }
}

}  // namespace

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
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  const int64_t rows = tokens * (kQueryHeads + kKeyHeads);
  qk_norm_rope_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      static_cast<const __half*>(query_ptr),
      static_cast<const __half*>(key_ptr),
      static_cast<const __half*>(query_weight_ptr),
      static_cast<const __half*>(key_weight_ptr),
      static_cast<const int64_t*>(positions_ptr),
      static_cast<const float*>(cos_sin_cache_ptr),
      static_cast<__half*>(query_output_ptr),
      static_cast<__half*>(key_output_ptr),
      tokens,
      query_token_stride,
      key_token_stride,
      max_position,
      eps);
}
