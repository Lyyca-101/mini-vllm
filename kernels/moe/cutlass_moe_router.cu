// CUTLASS SM80 FP16 Router GEMM and CUDA warp-parallel top-k for Qwen3-MoE.
//
// Computes logits [T,128] = hidden_states [T,2048] * router_weight^T,
// then selects top-k(8) with warp reductions and computes algebraically
// equivalent FP32 normalized selected weights.
//
// Decode (T <= 16) replaces the CUTLASS device GEMM with a split-K kernel:
// the 64x128 tile ran a SINGLE CTA streaming the whole 0.5MB weight
// (~32us/layer, see docs/kernel_notes/decode_step_kernel_breakdown.md),
// while the split kernel covers 8 K-chunks x 16 expert groups = 128 CTAs
// and the top-k stage sums the fp32 partials in fixed order (bit-
// deterministic) while writing the fp16 logits it used to read.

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
#include <cstdlib>

namespace {

constexpr int kHiddenSize = 2048;
constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr int kThreads = 128;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;
constexpr int kTopKCandidates = kWarps * kTopK;
// Decode split path: 16 token lanes x 8 expert lanes per block, 8 K-splits
// x 16 expert groups = 128 CTAs on a 108-SM part; batches above
// kSplitDefaultMaxTokens stay on the CUTLASS device GEMM.
constexpr int kSplitMaxTokens = 16;
constexpr int kSplitCount = 8;
constexpr int kSplitExpertsPerBlock = 8;
constexpr int kSplitChunk = kHiddenSize / kSplitCount;
// Empirical A/B on A800: 1.32x/1.31x/1.23x at T=1/2/4, 1.00x at T=8 and
// 0.76x at T=16 (the activation re-reads across 8 expert lanes start to
// dominate), so the split path serves decode batches only.
constexpr int kSplitDefaultMaxTokens = 4;

// Read per call (not statically cached) so tests and A/B harnesses can
// flip the env within one process; getenv costs ~100ns against a ~15ms
// decode step.
int router_split_max_tokens() {
  const char* env = std::getenv("CUTLASS_MOE_ROUTER_SPLIT_MAX_T");
  if (env == nullptr) {
    return kSplitDefaultMaxTokens;
  }
  const int parsed = std::atoi(env);
  return parsed >= 0 ? parsed : kSplitDefaultMaxTokens;
}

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

__global__ void router_gemm_split_kernel(
    const __half* __restrict__ hidden_states,  // [T, 2048]
    const __half* __restrict__ router_weight,  // [128, 2048]
    float* __restrict__ partials,              // [8, T, 128]
    int num_tokens) {
  const int split = blockIdx.x;
  const int expert =
      blockIdx.y * kSplitExpertsPerBlock + threadIdx.y;
  const int token = threadIdx.x;
  if (token >= num_tokens) {
    return;
  }
  const int k0 = split * kSplitChunk;
  const __half* hidden_row = hidden_states + token * kHiddenSize + k0;
  const __half* weight_row = router_weight + expert * kHiddenSize + k0;
  // Threads sharing an expert read the same weight element (one sector per
  // warp load), so the dominant 0.5MB weight stream stays coalesced.
  float accumulator = 0.0f;
  for (int k = 0; k < kSplitChunk; ++k) {
    accumulator += __half2float(hidden_row[k]) * __half2float(weight_row[k]);
  }
  partials[(split * num_tokens + token) * kNumExperts + expert] =
      accumulator;
}

__global__ void router_softmax_topk_kernel(
    __half* __restrict__ router_logits,
    __half* __restrict__ router_weights,
    int32_t* __restrict__ expert_ids,
    const float* __restrict__ router_partials,
    int split_count,
    int64_t num_tokens) {
  const int64_t token = blockIdx.x;
  const int expert = threadIdx.x;
  if (token >= num_tokens || expert >= kNumExperts) {
    return;
  }

  float logit;
  if (router_partials == nullptr) {
    logit = __half2float(router_logits[token * kNumExperts + expert]);
  } else {
    // Split path: nobody reads router_logits as input, so writing the fp16
    // logits back here (for diagnostics) races with nothing. Ascending
    // split order keeps the sum bit-deterministic. Selection uses the
    // ROUNDED value so the emitted ids are exactly top-k of the emitted
    // logits (the stable-route oracle checks this; the unrounded fp32
    // would resolve fp16 ties differently).
    logit = 0.0f;
    for (int split = 0; split < split_count; ++split) {
      logit += router_partials[
          (split * num_tokens + token) * kNumExperts + expert];
    }
    const __half rounded = __float2half_rn(logit);
    router_logits[token * kNumExperts + expert] = rounded;
    logit = __half2float(rounded);
  }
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

extern "C" int cutlass_moe_router_split_max_tokens() {
  return router_split_max_tokens();
}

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

extern "C" int cutlass_moe_router_split_gemm_launch(
    const void* hidden_states_ptr,
    const void* router_weight_ptr,
    float* router_partials_ptr,
    int64_t num_tokens,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  const dim3 block(kSplitMaxTokens, kSplitExpertsPerBlock);
  const dim3 grid(
      kSplitCount,
      kNumExperts / kSplitExpertsPerBlock);
  router_gemm_split_kernel<<<grid, block, 0, stream>>>(
      static_cast<const __half*>(hidden_states_ptr),
      static_cast<const __half*>(router_weight_ptr),
      router_partials_ptr,
      static_cast<int>(num_tokens));
  return cudaGetLastError() == cudaSuccess ? 0 : 5;
}

extern "C" int cutlass_moe_router_topk_launch(
    void* router_logits_ptr,
    void* router_weights_ptr,
    int32_t* expert_ids_ptr,
    const void* router_partials_ptr,
    int split_count,
    int64_t num_tokens,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  router_softmax_topk_kernel<<<
      static_cast<unsigned>(num_tokens), kThreads, 0, stream>>>(
      static_cast<__half*>(router_logits_ptr),
      static_cast<__half*>(router_weights_ptr),
      expert_ids_ptr,
      static_cast<const float*>(router_partials_ptr),
      split_count,
      num_tokens);
  return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int cutlass_moe_router_launch(
    const void* hidden_states_ptr,
    const void* router_weight_ptr,
    void* router_logits_ptr,
    void* router_weights_ptr,
    int32_t* expert_ids_ptr,
    float* router_partials_ptr,
    int64_t num_tokens,
    void* stream_ptr) {
  if (num_tokens <= router_split_max_tokens() && router_partials_ptr != nullptr) {
    const int split_status = cutlass_moe_router_split_gemm_launch(
        hidden_states_ptr,
        router_weight_ptr,
        router_partials_ptr,
        num_tokens,
        stream_ptr);
    if (split_status != 0) {
      return split_status;
    }
    return cutlass_moe_router_topk_launch(
        router_logits_ptr,
        router_weights_ptr,
        expert_ids_ptr,
        router_partials_ptr,
        kSplitCount,
        num_tokens,
        stream_ptr);
  }
  const int gemm_status = cutlass_moe_router_gemm_launch(
      hidden_states_ptr,
      router_weight_ptr,
      router_logits_ptr,
      num_tokens,
      stream_ptr);
  if (gemm_status != 0) {
    return gemm_status;
  }
  return cutlass_moe_router_topk_launch(
      router_logits_ptr,
      router_weights_ptr,
      expert_ids_ptr,
      nullptr,
      0,
      num_tokens,
      stream_ptr);
}
