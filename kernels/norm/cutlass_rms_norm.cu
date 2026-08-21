// Qwen3 FP16 RMSNorm and fused residual-add + RMSNorm V0.
//
// One CTA owns one logical row. CuTe tensor views describe the flat row-major
// inputs and outputs. Each thread keeps its FP32 values in registers while a
// warp-shuffle/CTA reduction computes inverse RMS, so the fused path can write
// the rounded residual without using that rounded value for normalization.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

template <int kHiddenSize>
struct RMSNormConfig;

template <>
struct RMSNormConfig<128> {
  static constexpr int kThreads = 128;
};

template <>
struct RMSNormConfig<2048> {
  static constexpr int kThreads = 256;
};

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

template <bool kAddResidual, int kHiddenSize>
__global__ void rms_norm_kernel(
    const __half* __restrict__ x_ptr,
    const __half* __restrict__ residual_ptr,
    const __half* __restrict__ weight_ptr,
    __half* __restrict__ output_ptr,
    __half* __restrict__ residual_output_ptr,
    int64_t rows,
    float eps) {
  using namespace cute;
  constexpr int kThreads = RMSNormConfig<kHiddenSize>::kThreads;
  constexpr int kValuesPerThread = kHiddenSize / kThreads;
  constexpr int kWarps = kThreads / 32;
  static_assert(kHiddenSize % kThreads == 0);

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;

  auto x = make_tensor(
      make_gmem_ptr(x_ptr),
      make_layout(
          make_shape(rows, int64_t(kHiddenSize)),
          make_stride(int64_t(kHiddenSize), int64_t(1))));
  auto weight = make_tensor(
      make_gmem_ptr(weight_ptr),
      make_layout(make_shape(int64_t(kHiddenSize))));
  auto output = make_tensor(
      make_gmem_ptr(output_ptr),
      make_layout(
          make_shape(rows, int64_t(kHiddenSize)),
          make_stride(int64_t(kHiddenSize), int64_t(1))));

  float values[kValuesPerThread];
  float square_sum = 0.0f;

#pragma unroll
  for (int index = 0; index < kValuesPerThread; ++index) {
    const int hidden = tid + index * kThreads;
    float value = __half2float(x(row, hidden));
    if constexpr (kAddResidual) {
      value += __half2float(residual_ptr[row * kHiddenSize + hidden]);
      residual_output_ptr[row * kHiddenSize + hidden] =
          __float2half_rn(value);
    }
    values[index] = value;
    square_sum = fmaf(value, value, square_sum);
  }

  square_sum = warp_sum(square_sum);
  __shared__ float warp_sums[kWarps];
  __shared__ float inverse_rms;
  if (lane == 0) {
    warp_sums[warp] = square_sum;
  }
  __syncthreads();

  if (warp == 0) {
    float block_sum = lane < kWarps ? warp_sums[lane] : 0.0f;
    block_sum = warp_sum(block_sum);
    if (lane == 0) {
      inverse_rms = rsqrtf(block_sum / float(kHiddenSize) + eps);
    }
  }
  __syncthreads();

#pragma unroll
  for (int index = 0; index < kValuesPerThread; ++index) {
    const int hidden = tid + index * kThreads;
    const __half normalized =
        __float2half_rn(values[index] * inverse_rms);
    output(row, hidden) = __hmul(normalized, weight(hidden));
  }
}

template <bool kAddResidual, int kHiddenSize>
void launch_rms_norm_shape(
    const void* x_ptr,
    const void* residual_ptr,
    const void* weight_ptr,
    void* output_ptr,
    void* residual_output_ptr,
    int64_t rows,
    float eps,
    cudaStream_t stream) {
  constexpr int kThreads = RMSNormConfig<kHiddenSize>::kThreads;
  rms_norm_kernel<kAddResidual, kHiddenSize><<<
      static_cast<unsigned>(rows), kThreads, 0, stream>>>(
      static_cast<const __half*>(x_ptr),
      static_cast<const __half*>(residual_ptr),
      static_cast<const __half*>(weight_ptr),
      static_cast<__half*>(output_ptr),
      static_cast<__half*>(residual_output_ptr),
      rows,
      eps);
}

}  // namespace

extern "C" void cutlass_rms_norm_launch(
    const void* x_ptr,
    const void* residual_ptr,
    const void* weight_ptr,
    void* output_ptr,
    void* residual_output_ptr,
    int64_t rows,
    int64_t hidden_size,
    float eps,
    bool add_residual,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  if (hidden_size == 128) {
    if (add_residual) {
      launch_rms_norm_shape<true, 128>(x_ptr, residual_ptr, weight_ptr,
          output_ptr, residual_output_ptr, rows, eps, stream);
    } else {
      launch_rms_norm_shape<false, 128>(x_ptr, nullptr, weight_ptr,
          output_ptr, nullptr, rows, eps, stream);
    }
  } else if (add_residual) {
    launch_rms_norm_shape<true, 2048>(x_ptr, residual_ptr, weight_ptr,
        output_ptr, residual_output_ptr, rows, eps, stream);
  } else {
    launch_rms_norm_shape<false, 2048>(x_ptr, nullptr, weight_ptr,
        output_ptr, nullptr, rows, eps, stream);
  }
}
