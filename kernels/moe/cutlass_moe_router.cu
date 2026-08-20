// CUTLASS SM80 FP16 Router GEMM and CUDA softmax/top-k for Qwen3-MoE.
//
// Computes logits [T,128] = hidden_states [T,2048] * router_weight^T,
// then applies FP32 softmax, top-k(8), and selected-weight normalization.

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kHiddenSize = 2048;
constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr int kThreads = 128;

using Element = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute = float;
using RouterGemm = cutlass::gemm::device::Gemm<
    Element,
    cutlass::layout::RowMajor,
    Element,
    cutlass::layout::ColumnMajor,
    Element,
    cutlass::layout::RowMajor,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64, 128, 32>,
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<
        Element,
        128 / cutlass::sizeof_bits<Element>::value,
        ElementAccumulator,
        ElementCompute>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,
    3>;

__global__ void router_softmax_topk_kernel(
    const __half* __restrict__ router_logits,
    __half* __restrict__ router_weights,
    int32_t* __restrict__ expert_ids,
    int64_t num_tokens) {
  const int64_t token = blockIdx.x;
  const int expert = threadIdx.x;
  if (token >= num_tokens || expert >= kNumExperts) {
    return;
  }

  __shared__ float probabilities[kNumExperts];
  __shared__ float reduction[kNumExperts];
  __shared__ float maximum;

  const float logit = __half2float(
      router_logits[token * kNumExperts + expert]);
  reduction[expert] = logit;
  __syncthreads();

  for (int stride = kNumExperts / 2; stride > 0; stride /= 2) {
    if (expert < stride) {
      reduction[expert] = fmaxf(
          reduction[expert],
          reduction[expert + stride]);
    }
    __syncthreads();
  }

  if (expert == 0) {
    maximum = reduction[0];
  }
  __syncthreads();
  const float exponent = __expf(logit - maximum);
  probabilities[expert] = exponent;
  reduction[expert] = exponent;
  __syncthreads();

  for (int stride = kNumExperts / 2; stride > 0; stride /= 2) {
    if (expert < stride) {
      reduction[expert] += reduction[expert + stride];
    }
    __syncthreads();
  }

  probabilities[expert] /= reduction[0];
  __syncthreads();

  if (expert == 0) {
    float selected_values[kTopK];
    int selected_ids[kTopK];
    float selected_sum = 0.0f;

    for (int route = 0; route < kTopK; ++route) {
      float best_value = -1.0f;
      int best_expert = 0;
      for (int candidate = 0; candidate < kNumExperts; ++candidate) {
        const float value = probabilities[candidate];
        if (value > best_value ||
            (value == best_value && candidate < best_expert)) {
          best_value = value;
          best_expert = candidate;
        }
      }
      selected_values[route] = best_value;
      selected_ids[route] = best_expert;
      selected_sum += best_value;
      probabilities[best_expert] = -1.0f;
    }

    for (int route = 0; route < kTopK; ++route) {
      const int64_t output_index = token * kTopK + route;
      expert_ids[output_index] = selected_ids[route];
      router_weights[output_index] = __float2half_rn(
          selected_values[route] / selected_sum);
    }
  }
}

}  // namespace

extern "C" int cutlass_moe_router_gemm_launch(
    const void* hidden_states_ptr,
    const void* router_weight_ptr,
    void* router_logits_ptr,
    int64_t num_tokens,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  auto hidden_states = static_cast<const Element*>(hidden_states_ptr);
  auto router_weight = static_cast<const Element*>(router_weight_ptr);
  auto router_logits = static_cast<Element*>(router_logits_ptr);

  typename RouterGemm::Arguments arguments(
      {static_cast<int>(num_tokens), kNumExperts, kHiddenSize},
      {hidden_states, kHiddenSize},
      {router_weight, kHiddenSize},
      {router_logits, kNumExperts},
      {router_logits, kNumExperts},
      {1.0f, 0.0f});

  RouterGemm gemm;
  cutlass::Status status = gemm.can_implement(arguments);
  if (status != cutlass::Status::kSuccess) {
    return 1;
  }
  status = gemm.initialize(arguments, nullptr, stream);
  if (status != cutlass::Status::kSuccess) {
    return 2;
  }
  status = gemm.run(stream);
  if (status != cutlass::Status::kSuccess) {
    return 3;
  }
  return 0;
}

extern "C" int cutlass_moe_router_topk_launch(
    const void* router_logits_ptr,
    void* router_weights_ptr,
    int32_t* expert_ids_ptr,
    int64_t num_tokens,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  router_softmax_topk_kernel<<<
      static_cast<unsigned>(num_tokens), kThreads, 0, stream>>>(
      reinterpret_cast<const __half*>(router_logits_ptr),
      static_cast<__half*>(router_weights_ptr),
      expert_ids_ptr,
      num_tokens);
  return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int cutlass_moe_router_launch(
    const void* hidden_states_ptr,
    const void* router_weight_ptr,
    void* router_logits_ptr,
    void* router_weights_ptr,
    int32_t* expert_ids_ptr,
    int64_t num_tokens,
    void* stream_ptr) {
  const int gemm_status = cutlass_moe_router_gemm_launch(
      hidden_states_ptr,
      router_weight_ptr,
      router_logits_ptr,
      num_tokens,
      stream_ptr);
  if (gemm_status != 0) {
    return gemm_status;
  }
  const int topk_status = cutlass_moe_router_topk_launch(
      router_logits_ptr,
      router_weights_ptr,
      expert_ids_ptr,
      num_tokens,
      stream_ptr);
  return topk_status == 0 ? 0 : 4;
}
