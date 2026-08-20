// CUTLASS SM80 FP16 Router GEMM and CUDA warp-parallel top-k for Qwen3-MoE.
//
// Computes logits [T,128] = hidden_states [T,2048] * router_weight^T,
// then selects top-k(8) with warp reductions and computes algebraically
// equivalent FP32 normalized selected weights.

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace {

constexpr int kHiddenSize = 2048;
constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr int kThreads = 128;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;
constexpr int kTopKCandidates = kWarps * kTopK;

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

__device__ __forceinline__ void warp_argmax(
    float& value,
    int& expert_id) {
  constexpr unsigned kFullMask = 0xffffffffu;
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    const float other_value = __shfl_down_sync(
        kFullMask, value, offset);
    const int other_id = __shfl_down_sync(
        kFullMask, expert_id, offset);
    if (other_value > value ||
        (other_value == value && other_id < expert_id)) {
      value = other_value;
      expert_id = other_id;
    }
  }
}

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

  const float logit = __half2float(
      router_logits[token * kNumExperts + expert]);
  const int lane = expert % kWarpSize;
  const int warp = expert / kWarpSize;
  constexpr unsigned kFullMask = 0xffffffffu;

  __shared__ float warp_topk_values[kTopKCandidates];
  __shared__ int warp_topk_ids[kTopKCandidates];

  float candidate_value = logit;
  const int candidate_id = expert;
  for (int route = 0; route < kTopK; ++route) {
    float winner_value = candidate_value;
    int winner_id = candidate_id;
    warp_argmax(winner_value, winner_id);
    winner_id = __shfl_sync(kFullMask, winner_id, 0);
    if (lane == 0) {
      const int candidate_index = warp * kTopK + route;
      warp_topk_values[candidate_index] = winner_value;
      warp_topk_ids[candidate_index] = winner_id;
    }
    if (candidate_id == winner_id) {
      candidate_value = -FLT_MAX;
    }
  }
  __syncthreads();

  if (warp != 0) {
    return;
  }

  candidate_value = warp_topk_values[lane];
  int merged_candidate_id = warp_topk_ids[lane];
  float selected_logits[kTopK];
  int selected_ids[kTopK];
  for (int route = 0; route < kTopK; ++route) {
    float winner_value = candidate_value;
    int winner_id = merged_candidate_id;
    warp_argmax(winner_value, winner_id);
    winner_id = __shfl_sync(kFullMask, winner_id, 0);
    if (lane == 0) {
      selected_logits[route] = winner_value;
      selected_ids[route] = winner_id;
    }
    if (merged_candidate_id == winner_id) {
      candidate_value = -FLT_MAX;
    }
  }

  if (lane == 0) {
    float selected_exponents[kTopK];
    float selected_sum = 0.0f;
    for (int route = 0; route < kTopK; ++route) {
      selected_exponents[route] = __expf(
          selected_logits[route] - selected_logits[0]);
      selected_sum += selected_exponents[route];
    }
    for (int route = 0; route < kTopK; ++route) {
      const int64_t output_index = token * kTopK + route;
      expert_ids[output_index] = selected_ids[route];
      router_weights[output_index] = __float2half_rn(
          selected_exponents[route] / selected_sum);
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
