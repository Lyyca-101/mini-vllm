// Qwen3-MoE route combine V0 implemented with CuTe tensor views.
//
// One CTA owns one original token. Threads stream the eight dispatched expert
// rows, accumulate in FP32, and write the FP16 combined token without
// materializing a [T, top_k, H] gather tensor.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kHiddenSize = 2048;
constexpr int kTopK = 8;
constexpr int kThreads = 256;

__global__ void moe_combine_kernel(
    const __half* __restrict__ expert_outputs_ptr,
    const int32_t* __restrict__ route_positions_ptr,
    const float* __restrict__ router_weights_ptr,
    __half* __restrict__ output_ptr,
    int64_t num_tokens) {
  using namespace cute;

  const int64_t token = static_cast<int64_t>(blockIdx.x);
  if (token >= num_tokens) {
    return;
  }

  auto expert_outputs = make_tensor(
      make_gmem_ptr(expert_outputs_ptr),
      make_layout(
          make_shape(num_tokens * int64_t(kTopK), int64_t(kHiddenSize)),
          make_stride(int64_t(kHiddenSize), int64_t(1))));
  auto route_positions = make_tensor(
      make_gmem_ptr(route_positions_ptr),
      make_layout(
          make_shape(num_tokens, int64_t(kTopK)),
          make_stride(int64_t(kTopK), int64_t(1))));
  auto router_weights = make_tensor(
      make_gmem_ptr(router_weights_ptr),
      make_layout(
          make_shape(num_tokens, int64_t(kTopK)),
          make_stride(int64_t(kTopK), int64_t(1))));
  auto output = make_tensor(
      make_gmem_ptr(output_ptr),
      make_layout(
          make_shape(num_tokens, int64_t(kHiddenSize)),
          make_stride(int64_t(kHiddenSize), int64_t(1))));

  __shared__ int32_t positions[kTopK];
  __shared__ float weights[kTopK];
  if (threadIdx.x < kTopK) {
    positions[threadIdx.x] = route_positions(token, threadIdx.x);
    weights[threadIdx.x] = router_weights(token, threadIdx.x);
  }
  __syncthreads();

  for (int hidden = threadIdx.x; hidden < kHiddenSize; hidden += kThreads) {
    float accumulator = 0.0f;
#pragma unroll
    for (int route = 0; route < kTopK; ++route) {
      accumulator +=
          __half2float(expert_outputs(positions[route], hidden)) *
          weights[route];
    }
    output(token, hidden) = __float2half_rn(accumulator);
  }
}

}  // namespace

extern "C" void cutlass_moe_combine_launch(
    const void* expert_outputs_ptr,
    const int32_t* route_positions_ptr,
    const float* router_weights_ptr,
    void* output_ptr,
    int64_t num_tokens,
    void* stream) {
  moe_combine_kernel<<<
      static_cast<unsigned>(num_tokens),
      kThreads,
      0,
      static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(expert_outputs_ptr),
      route_positions_ptr,
      router_weights_ptr,
      static_cast<__half*>(output_ptr),
      num_tokens);
}
