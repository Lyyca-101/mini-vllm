// Stable Qwen3-MoE dispatch V1 implemented with CuTe tensor views.
//
// The pipeline builds per-assignment-block expert histograms, scans them into
// expert/block offsets, computes stable route positions, and finally performs
// a 128-bit hidden-state scatter.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kHiddenSize = 2048;
constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr int kAssignmentsPerBlock = 256;
constexpr int kVectorBytes = 16;
constexpr int kVectorsPerHidden =
    kHiddenSize * sizeof(__half) / kVectorBytes;

static_assert(kVectorsPerHidden == kAssignmentsPerBlock);

__global__ void block_histogram_kernel(
    const int32_t* __restrict__ expert_ids_ptr,
    int32_t* __restrict__ block_counts_ptr,
    int64_t assignments,
    int64_t assignment_blocks) {
  using namespace cute;

  __shared__ int32_t counts[kNumExperts];
  if (threadIdx.x < kNumExperts) {
    counts[threadIdx.x] = 0;
  }
  __syncthreads();

  const int64_t assignment =
      static_cast<int64_t>(blockIdx.x) * kAssignmentsPerBlock + threadIdx.x;
  auto expert_ids = make_tensor(
      make_gmem_ptr(expert_ids_ptr),
      make_layout(make_shape(assignments), make_stride(int64_t(1))));
  if (assignment < assignments) {
    atomicAdd(&counts[expert_ids(assignment)], 1);
  }
  __syncthreads();

  auto block_counts = make_tensor(
      make_gmem_ptr(block_counts_ptr),
      make_layout(
          make_shape(assignment_blocks, int64_t(kNumExperts)),
          make_stride(int64_t(kNumExperts), int64_t(1))));
  if (threadIdx.x < kNumExperts) {
    block_counts(blockIdx.x, threadIdx.x) = counts[threadIdx.x];
  }
}

__global__ void block_prefix_kernel(
    const int32_t* __restrict__ block_counts_ptr,
    int32_t* __restrict__ block_offsets_ptr,
    int32_t* __restrict__ expert_offsets_ptr,
    int64_t assignment_blocks) {
  using namespace cute;

  const int expert = threadIdx.x;
  auto block_counts = make_tensor(
      make_gmem_ptr(block_counts_ptr),
      make_layout(
          make_shape(assignment_blocks, int64_t(kNumExperts)),
          make_stride(int64_t(kNumExperts), int64_t(1))));
  auto block_offsets = make_tensor(
      make_gmem_ptr(block_offsets_ptr),
      make_layout(
          make_shape(assignment_blocks, int64_t(kNumExperts)),
          make_stride(int64_t(kNumExperts), int64_t(1))));

  int running = 0;
  for (int64_t block = 0; block < assignment_blocks; ++block) {
    block_offsets(block, expert) = running;
    running += block_counts(block, expert);
  }

  __shared__ int32_t inclusive_counts[kNumExperts];
  inclusive_counts[expert] = running;
  __syncthreads();

#pragma unroll
  for (int offset = 1; offset < kNumExperts; offset <<= 1) {
    const int addend =
        expert >= offset ? inclusive_counts[expert - offset] : 0;
    __syncthreads();
    inclusive_counts[expert] += addend;
    __syncthreads();
  }

  if (expert == 0) {
    expert_offsets_ptr[0] = 0;
  }
  expert_offsets_ptr[expert + 1] = inclusive_counts[expert];
}

template <typename RouterWeight>
__global__ void route_position_kernel(
    const int32_t* __restrict__ expert_ids_ptr,
    const RouterWeight* __restrict__ router_weights_ptr,
    const int32_t* __restrict__ block_offsets_ptr,
    const int32_t* __restrict__ expert_offsets_ptr,
    int32_t* __restrict__ sorted_expert_ids_ptr,
    int32_t* __restrict__ token_indices_ptr,
    int32_t* __restrict__ route_indices_ptr,
    int32_t* __restrict__ route_positions_ptr,
    RouterWeight* __restrict__ sorted_router_weights_ptr,
    int64_t assignments,
    int64_t assignment_blocks) {
  using namespace cute;

  const int lane = threadIdx.x;
  const int64_t assignment =
      static_cast<int64_t>(blockIdx.x) * kAssignmentsPerBlock + lane;
  __shared__ int32_t block_expert_ids[kAssignmentsPerBlock];
  block_expert_ids[lane] =
      assignment < assignments ? expert_ids_ptr[assignment] : -1;
  __syncthreads();
  if (assignment >= assignments) {
    return;
  }

  const int32_t expert = block_expert_ids[lane];
  int32_t local_rank = 0;
  for (int prior = 0; prior < lane; ++prior) {
    local_rank += block_expert_ids[prior] == expert;
  }

  auto block_offsets = make_tensor(
      make_gmem_ptr(block_offsets_ptr),
      make_layout(
          make_shape(assignment_blocks, int64_t(kNumExperts)),
          make_stride(int64_t(kNumExperts), int64_t(1))));
  const int32_t position = expert_offsets_ptr[expert] +
      block_offsets(blockIdx.x, expert) + local_rank;
  const int32_t token = assignment / kTopK;
  const int32_t route = assignment % kTopK;

  route_positions_ptr[assignment] = position;
  sorted_expert_ids_ptr[position] = expert;
  token_indices_ptr[position] = token;
  route_indices_ptr[position] = route;
  sorted_router_weights_ptr[position] = router_weights_ptr[assignment];
}

__global__ void hidden_scatter_kernel(
    const uint4* __restrict__ hidden_states_ptr,
    const int32_t* __restrict__ route_positions_ptr,
    uint4* __restrict__ dispatched_hidden_ptr,
    int64_t assignments) {
  const int64_t assignment = static_cast<int64_t>(blockIdx.x);
  if (assignment >= assignments) {
    return;
  }
  const int64_t token = assignment / kTopK;
  const int64_t position = route_positions_ptr[assignment];
  dispatched_hidden_ptr[position * kVectorsPerHidden + threadIdx.x] =
      hidden_states_ptr[token * kVectorsPerHidden + threadIdx.x];
}

}  // namespace

extern "C" void cutlass_moe_histogram_launch(
    const int32_t* expert_ids_ptr,
    int32_t* block_counts_ptr,
    int64_t assignments,
    int64_t assignment_blocks,
    void* stream) {
  block_histogram_kernel<<<
      static_cast<unsigned>(assignment_blocks),
      kAssignmentsPerBlock,
      0,
      static_cast<cudaStream_t>(stream)>>>(
      expert_ids_ptr, block_counts_ptr, assignments, assignment_blocks);
}

extern "C" void cutlass_moe_prefix_launch(
    const int32_t* block_counts_ptr,
    int32_t* block_offsets_ptr,
    int32_t* expert_offsets_ptr,
    int64_t assignment_blocks,
    void* stream) {
  block_prefix_kernel<<<
      1,
      kNumExperts,
      0,
      static_cast<cudaStream_t>(stream)>>>(
      block_counts_ptr,
      block_offsets_ptr,
      expert_offsets_ptr,
      assignment_blocks);
}

extern "C" void cutlass_moe_scatter_launch(
    const void* hidden_states_ptr,
    const int32_t* expert_ids_ptr,
    const void* router_weights_ptr,
    const int32_t* block_offsets_ptr,
    const int32_t* expert_offsets_ptr,
    void* dispatched_hidden_ptr,
    int32_t* sorted_expert_ids_ptr,
    int32_t* token_indices_ptr,
    int32_t* route_indices_ptr,
    int32_t* route_positions_ptr,
    void* sorted_router_weights_ptr,
    bool copy_hidden_states,
    bool router_weights_fp16,
    int64_t assignments,
    int64_t assignment_blocks,
    void* stream) {
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (router_weights_fp16) {
    route_position_kernel<__half><<<
        static_cast<unsigned>(assignment_blocks),
        kAssignmentsPerBlock,
        0,
        cuda_stream>>>(
        expert_ids_ptr,
        static_cast<const __half*>(router_weights_ptr),
        block_offsets_ptr,
        expert_offsets_ptr,
        sorted_expert_ids_ptr,
        token_indices_ptr,
        route_indices_ptr,
        route_positions_ptr,
        static_cast<__half*>(sorted_router_weights_ptr),
        assignments,
        assignment_blocks);
  } else {
    route_position_kernel<float><<<
        static_cast<unsigned>(assignment_blocks),
        kAssignmentsPerBlock,
        0,
        cuda_stream>>>(
        expert_ids_ptr,
        static_cast<const float*>(router_weights_ptr),
        block_offsets_ptr,
        expert_offsets_ptr,
        sorted_expert_ids_ptr,
        token_indices_ptr,
        route_indices_ptr,
        route_positions_ptr,
        static_cast<float*>(sorted_router_weights_ptr),
        assignments,
        assignment_blocks);
  }
  if (copy_hidden_states) {
    hidden_scatter_kernel<<<
        static_cast<unsigned>(assignments),
        kVectorsPerHidden,
        0,
        cuda_stream>>>(
        static_cast<const uint4*>(hidden_states_ptr),
        route_positions_ptr,
        static_cast<uint4*>(dispatched_hidden_ptr),
        assignments);
  }
}
