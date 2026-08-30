// CuTe SM80 tensor-core grouped W4A16 GEMM for Qwen3 expert projections.
//
// Fixed shape contracts:
//   gate/up: K=2048, N=768,  G=16
//   down:    K=768,  N=2048, G=6
// Inputs are FP16 activations/scales plus legacy GPTQ INT4 weights with group
// size 128 and canonical g_idx (desc_act=false). Outputs accumulate to FP32.
// A vectorized SwiGLU stage consumes FP32 gate/up outputs and emits the FP16
// intermediate required by the down projection.
//
// The packed layout and (raw_zero + 1) rule match quant_gemm/cutlass_w4a16.cu.
// A metadata kernel builds expert tile-prefix offsets entirely on the GPU.
// Main-kernel CTAs use a flat tile id and binary-search that prefix, avoiding
// both a device-to-host offsets sync and a max-M launch for every expert.
//
// V3 keeps V2's scheduler, single-stage cp.async activation loads, fused GPTQ
// dequantization, and SM80 tensor-core MMA. The N tile widens from 64 to 128,
// halving repeated activation loads. Separate 64x128 hidden and 128x128 weight
// layouts use 48 KiB shared memory; one thread owns each N column, so zero and
// scale stay in registers without a shared broadcast barrier. A compile-time
// pre-dequantized branch exists only for controlled benchmarking.
//
// V4 register-stages the packed weight words of a K tile before dequantizing
// so each thread keeps sixteen independent loads in flight instead of one
// dependent load per iteration; per-weight arithmetic is unchanged.
//
// V5 templateizes the M tile: kBlockM=16 serves decode shapes where M_e is
// tiny, cutting the eightfold M-padding waste of the 64-row tile while
// keeping weight traffic identical (one row tile per sparse expert either
// way); kBlockM=64 stays for larger assignments. The launcher picks by
// total assignments with the threshold below.
//
// V6 replaces the reference-grade cute::cooperative_gemm with a hand-written
// warp-tiled mainloop modeled on CUTLASS's sgemm_sm80 tutorial: swizzled
// K-major operand tiles in dynamic shared memory, LDSM shared-to-register
// copies with per-k-atom prefetch, and a kStages-deep cp.async pipeline for
// activations. The int4 weights keep the V4 register staging but now
// prefetch the whole next K tile so the LDG latency hides behind the MMA of
// the current tile (two alternating staging buffers). Per-weight dequant
// arithmetic is unchanged, but the MMA accumulation order differs from
// cooperative_gemm, so outputs are tolerance-equal, not bit-equal.

#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm80.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr int kNumExperts = 128;
constexpr int kGroupSize = 128;
constexpr int kBlockN = 128;
constexpr int kBlockK = 128;
constexpr int kThreads = 128;
constexpr int kSwiGLUThreads = 256;
// Decode regime: with 128 experts this bounds the average rows per expert
// at 16, where the 16-row tile still reads each sparse expert's weights
// exactly once while doing 4x less MMA work than the 64-row tile.
constexpr int64_t kDecodeM16MaxAssignments = 2048;
constexpr int kDefaultStages = 1;

template <int kBlockM>
using GroupedTiledMma = std::conditional_t<
    kBlockM == 64,
    cute::TiledMMA<
        cute::MMA_Atom<cute::SM80_16x8x16_F32F16F16F32_TN>,
        cute::Layout<
            cute::Shape<cute::_2, cute::_2, cute::_1>,
            cute::Stride<cute::_1, cute::_2, cute::_0>>,
        cute::Tile<cute::_32, cute::_64, cute::_16>>,
    cute::TiledMMA<
        cute::MMA_Atom<cute::SM80_16x8x16_F32F16F16F32_TN>,
        cute::Layout<
            cute::Shape<cute::_1, cute::_4, cute::_1>,
            cute::Stride<cute::_1, cute::_1, cute::_0>>,
        cute::Tile<cute::_16, cute::_32, cute::_16>>>;

static_assert(
    cute::size(GroupedTiledMma<64>{}) == kThreads,
    "M64 MMA thread count mismatch");
static_assert(
    cute::size(GroupedTiledMma<16>{}) == kThreads,
    "M16 MMA thread count mismatch");
static_assert(
    kGroupSize == kBlockK, "one K tile must equal one GPTQ group");
static_assert(
    kBlockN == kThreads, "BlockN=128 dequant requires one thread per column");

// Per-CTA dynamic shared memory bytes for the staged swizzled operands.
template <int kBlockM, int kStages>
constexpr int grouped_w4a16_smem_bytes() {
  return (kBlockM * kBlockK + kBlockN * kBlockK) * kStages * 2;
}

template <int kNTiles, int kBlockM>
__global__ void grouped_w4a16_metadata_kernel(
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_tile_offsets) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }

  int32_t tile_prefix = 0;
  expert_tile_offsets[0] = 0;
  for (int expert = 0; expert < kNumExperts; ++expert) {
    const int32_t rows =
        expert_offsets[expert + 1] - expert_offsets[expert];
    const int32_t row_tiles = (rows + kBlockM - 1) / kBlockM;
    tile_prefix += row_tiles * kNTiles;
    expert_tile_offsets[expert + 1] = tile_prefix;
  }
}

template <
    bool kPredequantized,
    bool kIndexed,
    int kInputSize,
    int kOutputSize,
    int kBlockM,
    int kStages>
__global__ void grouped_w4a16_kernel(
    const cute::half_t* __restrict__ hidden_states_ptr,
    const int32_t* __restrict__ token_indices_ptr,
    const int32_t* __restrict__ qweight_ptr,
    const int32_t* __restrict__ qzeros_ptr,
    const cute::half_t* __restrict__ scales_ptr,
    const cute::half_t* __restrict__ predequantized_weight_ptr,
    const int32_t* __restrict__ expert_offsets_ptr,
    const int32_t* __restrict__ expert_tile_offsets_ptr,
    float* __restrict__ output_ptr,
    int64_t assignments) {
  using namespace cute;
  constexpr int kGroups = kInputSize / kGroupSize;
  constexpr int kNTiles = kOutputSize / kBlockN;
  constexpr int kKBlocks = kInputSize / kBlockK;
  constexpr int kValuesPerPackedWord = 8;
  constexpr int kVectorsPerRow = kBlockK / kValuesPerPackedWord;
  constexpr int kPackedRows = kBlockK / kValuesPerPackedWord;
  static_assert(kInputSize % kGroupSize == 0, "K must use group size 128");
  static_assert(kOutputSize % kBlockN == 0, "N tile must divide output size");
  static_assert(kBlockM == 64 || kBlockM == 16, "unsupported M tile");
  static_assert(kStages >= 1 && kStages <= 3, "unsupported stage count");
  using TiledMma = GroupedTiledMma<kBlockM>;

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  if (tile >= expert_tile_offsets_ptr[kNumExperts]) {
    return;
  }

  int low = 0;
  int high = kNumExperts;
  while (low < high) {
    const int mid = (low + high) / 2;
    if (expert_tile_offsets_ptr[mid + 1] <= tile) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  const int expert = low;
  const int32_t local_tile = tile - expert_tile_offsets_ptr[expert];
  const int32_t row_tile = local_tile / kNTiles;
  const int32_t col_tile = local_tile % kNTiles;
  const int64_t row_begin =
      static_cast<int64_t>(expert_offsets_ptr[expert]);
  const int64_t row_end =
      static_cast<int64_t>(expert_offsets_ptr[expert + 1]);
  const int64_t bm0 = row_begin + static_cast<int64_t>(row_tile) * kBlockM;
  const int64_t bn0 = static_cast<int64_t>(col_tile) * kBlockN;
  const int tid = threadIdx.x;

  auto qweight = make_tensor(
      make_gmem_ptr(qweight_ptr),
      make_layout(
          make_shape(
              int64_t(kNumExperts),
              int64_t(kInputSize / 8),
              int64_t(kOutputSize)),
          make_stride(
              int64_t((kInputSize / 8) * kOutputSize),
              int64_t(kOutputSize),
              int64_t(1))));
  auto qzeros = make_tensor(
      make_gmem_ptr(qzeros_ptr),
      make_layout(
          make_shape(
              int64_t(kNumExperts),
              int64_t(kGroups),
              int64_t(kOutputSize / 8)),
          make_stride(
              int64_t(kGroups * (kOutputSize / 8)),
              int64_t(kOutputSize / 8),
              int64_t(1))));
  auto scales = make_tensor(
      make_gmem_ptr(scales_ptr),
      make_layout(
          make_shape(
              int64_t(kNumExperts),
              int64_t(kGroups),
              int64_t(kOutputSize)),
          make_stride(
              int64_t(kGroups * kOutputSize),
              int64_t(kOutputSize),
              int64_t(1))));
  auto output = make_tensor(
      make_gmem_ptr(output_ptr),
      make_layout(
          make_shape(assignments, int64_t(kOutputSize)),
          make_stride(int64_t(kOutputSize), int64_t(1))));

  // Dynamic shared memory holds kStages swizzled K-major operand tiles.
  // The Swizzle<3,3,3> atom matches the sgemm_sm80 tutorial: it removes the
  // LDSM bank conflicts of a plain 128-half (256B) row stride.
  extern __shared__ __align__(16) char dynamic_smem[];
  auto swizzle_atom = composition(
      Swizzle<3, 3, 3>{},
      Layout<Shape<_8, Shape<_8, _8>>, Stride<_8, Stride<_1, _64>>>{});
  auto sA = make_tensor(
      make_smem_ptr(reinterpret_cast<cute::half_t*>(dynamic_smem)),
      tile_to_shape(
          swizzle_atom,
          Shape<Int<kBlockM>, _128, Int<kStages>>{}));
  auto sB = make_tensor(
      make_smem_ptr(
          reinterpret_cast<cute::half_t*>(dynamic_smem) +
          cute::cosize_v<decltype(sA.layout())>),
      tile_to_shape(
          swizzle_atom,
          Shape<_128, _128, Int<kStages>>{}));

  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tid);
  auto c_identity = make_identity_tensor(Shape<Int<kBlockM>, _128>{});
  auto c_coordinates = thr_mma.partition_C(c_identity);
  auto accumulator = thr_mma.make_fragment_C(c_coordinates);
  clear(accumulator);

  TiledCopy s2r_copy_a = make_tiled_copy_A(
      Copy_Atom<SM75_U32x4_LDSM_N, cute::half_t>{}, tiled_mma);
  TiledCopy s2r_copy_b = make_tiled_copy_B(
      Copy_Atom<SM75_U32x2_LDSM_N, cute::half_t>{}, tiled_mma);
  auto s2r_thr_copy_a = s2r_copy_a.get_slice(tid);
  auto s2r_thr_copy_b = s2r_copy_b.get_slice(tid);
  Tensor tXsA = s2r_thr_copy_a.partition_S(sA);  // (CPY,MMA_M,MMA_K,PIPE)
  Tensor tXsB = s2r_thr_copy_b.partition_S(sB);  // (CPY,MMA_N,MMA_K,PIPE)
  Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, Int<0>{}));
  Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, Int<0>{}));
  Tensor tXrA = s2r_thr_copy_a.retile_D(tCrA);   // (CPY,MMA_M,MMA_K)
  Tensor tXrB = s2r_thr_copy_b.retile_D(tCrB);   // (CPY,MMA_N,MMA_K)

  // Two alternating register staging buffers keep the weight LDGs of the
  // next K tile in flight across the whole MMA of the current one.
  int32_t staged_qwords[2][kPackedRows];
  int32_t sZero[2];
  float sScale[2];
  int sPreK[2];
  const int local_n = tid;
  const int global_n = static_cast<int>(bn0) + local_n;

  auto stage_activations = [&](int kb, int pipe) {
    for (int vector = tid; vector < kBlockM * kVectorsPerRow;
         vector += kThreads) {
      const int local_m = vector / kVectorsPerRow;
      const int local_k = (vector % kVectorsPerRow) * kValuesPerPackedWord;
      const int64_t global_m = bm0 + local_m;
      const bool valid = global_m < row_end;
      const int64_t safe_m = valid ? global_m : row_begin;
      int64_t source_m = safe_m;
      if constexpr (kIndexed) {
        source_m = token_indices_ptr[safe_m];
      }
      const auto source = reinterpret_cast<const uint4*>(
          hidden_states_ptr + source_m * kInputSize + kb + local_k);
      auto destination = reinterpret_cast<uint4*>(&sA(local_m, local_k, pipe));
      cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint4>::copy(
          *source, *destination, valid);
    }
    cute::cp_async_fence();
  };

  auto stage_weight_loads = [&](int kb, int buffer) {
    if constexpr (kPredequantized) {
      sPreK[buffer] = kb;
      return;
    }
    const int group = kb / kBlockK;
    #pragma unroll
    for (int packed_k = 0; packed_k < kPackedRows; ++packed_k) {
      const int global_k = kb + packed_k * kValuesPerPackedWord;
      staged_qwords[buffer][packed_k] =
          qweight(expert, global_k / kValuesPerPackedWord, global_n);
    }
    sZero[buffer] =
        ((qzeros(expert, group, global_n / 8) >> (4 * (global_n % 8))) &
         0xF) + 1;
    sScale[buffer] = static_cast<float>(scales(expert, group, global_n));
  };

  auto stage_weight_dequant = [&](int buffer, int pipe) {
    if constexpr (kPredequantized) {
      // Benchmark-only branch: straight 16B copies of FP16 weights.
      #pragma unroll
      for (int packed_k = 0; packed_k < kPackedRows; ++packed_k) {
        const auto source = reinterpret_cast<const uint4*>(
            predequantized_weight_ptr +
            (static_cast<int64_t>(expert) * kOutputSize + global_n) *
                kInputSize +
            sPreK[buffer] + packed_k * kValuesPerPackedWord);
        auto destination =
            reinterpret_cast<uint4*>(&sB(local_n, packed_k * 8, pipe));
        *destination = *source;
      }
    } else {
      const int zero = sZero[buffer];
      const float scale = sScale[buffer];
      #pragma unroll
      for (int packed_k = 0; packed_k < kPackedRows; ++packed_k) {
        const int32_t qword = staged_qwords[buffer][packed_k];
        uint4 packed_weight = make_uint4(0, 0, 0, 0);
        auto unpacked_weight = reinterpret_cast<__half*>(&packed_weight);
        #pragma unroll
        for (int value_index = 0; value_index < kValuesPerPackedWord;
             ++value_index) {
          const int qcode = (qword >> (4 * value_index)) & 0xF;
          unpacked_weight[value_index] = __float2half_rn(
              static_cast<float>(qcode - zero) * scale);
        }
        auto destination =
            reinterpret_cast<uint4*>(&sB(local_n, packed_k * 8, pipe));
        *destination = packed_weight;
      }
    }
  };

  // Prologue: stage tile 0, then put tile 1's weight loads in flight so
  // their latency hides behind the first MMA.
  stage_weight_loads(0, 0);
  stage_activations(0, 0);
  stage_weight_dequant(0, 0);
  if (kKBlocks > 1) {
    stage_weight_loads(kBlockK, 1);
  }
  cp_async_wait<0>();
  __syncthreads();

  CUTE_NO_UNROLL
  for (int kb = 0; kb < kInputSize; kb += kBlockK) {
    const int tile_index = kb / kBlockK;
    const int pipe = tile_index % kStages;
    const int next_tile = tile_index + 1;
    const int next_buffer = next_tile % 2;
    const int next_pipe = next_tile % kStages;

    cp_async_wait<0>();
    __syncthreads();

    // Consume: LDSM shared->register with per-k-atom prefetch, then MMA.
    Tensor tXsA_p = tXsA(_, _, _, pipe);
    Tensor tXsB_p = tXsB(_, _, _, pipe);
    constexpr int kAtomCount = kBlockK / 16;
    copy(s2r_copy_a, tXsA_p(_, _, Int<0>{}), tXrA(_, _, Int<0>{}));
    copy(s2r_copy_b, tXsB_p(_, _, Int<0>{}), tXrB(_, _, Int<0>{}));
    CUTE_UNROLL
    for (int k_atom = 0; k_atom < kAtomCount; ++k_atom) {
      if (k_atom + 1 < kAtomCount) {
        copy(s2r_copy_a, tXsA_p(_, _, k_atom + 1), tXrA(_, _, k_atom + 1));
        copy(s2r_copy_b, tXsB_p(_, _, k_atom + 1), tXrB(_, _, k_atom + 1));
      }
      cute::gemm(
          tiled_mma,
          tCrA(_, _, k_atom),
          tCrB(_, _, k_atom),
          accumulator);
    }

    // Produce the next tile. Activations go out via cp.async and the staged
    // weight registers dequantize into the next stage; both are issued from
    // the produce step, which every thread reaches only after finishing the
    // consume above, and the loop-top barrier of the next iteration makes
    // the writes visible. With kStages >= 2 the next stage was last
    // consumed kStages-1 tiles ago, so no extra barrier guards the write;
    // kStages == 1 reuses the stage just read and needs one.
    if (next_tile < kKBlocks) {
      if constexpr (kStages == 1) {
        __syncthreads();
      }
      stage_activations(next_tile * kBlockK, next_pipe);
      stage_weight_dequant(next_buffer, next_pipe);
      // The staging buffer just consumed is free again: put the loads for
      // the tile after next in flight so their latency hides behind the
      // upcoming MMA.
      if (next_tile + 1 < kKBlocks) {
        stage_weight_loads((next_tile + 1) * kBlockK, tile_index % 2);
      }
    }
  }

  CUTE_UNROLL
  for (int i = 0; i < size(accumulator); ++i) {
    const auto coordinate = c_coordinates(i);
    const int64_t global_m = bm0 + get<0>(coordinate);
    const int64_t global_n_out = bn0 + get<1>(coordinate);
    if (global_m < row_end) {
      output(global_m, global_n_out) = accumulator(i);
    }
  }
}
__device__ __forceinline__ float silu(float value) {
  return value / (1.0f + __expf(-value));
}

__global__ void moe_swiglu_kernel(
    const float* __restrict__ gate_ptr,
    const float* __restrict__ up_ptr,
    __half* __restrict__ output_ptr,
    int64_t vectors) {
  const int64_t vector =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vector >= vectors) {
    return;
  }

  const float4 gate = reinterpret_cast<const float4*>(gate_ptr)[vector];
  const float4 up = reinterpret_cast<const float4*>(up_ptr)[vector];
  __half2* output = reinterpret_cast<__half2*>(output_ptr);
  output[vector * 2] = __floats2half2_rn(
      silu(gate.x) * up.x,
      silu(gate.y) * up.y);
  output[vector * 2 + 1] = __floats2half2_rn(
      silu(gate.z) * up.z,
      silu(gate.w) * up.w);
}


int grouped_w4a16_stages() {
  static int cached = [] {
    const char* env = std::getenv("CUTLASS_MOE_GROUPED_W4A16_STAGES");
    if (env == nullptr) {
      return kDefaultStages;
    }
    const int parsed = std::atoi(env);
    return (parsed >= 1 && parsed <= 3) ? parsed : kDefaultStages;
  }();
  return cached;
}

template <
    bool kPredequantized,
    bool kIndexed,
    int kInputSize,
    int kOutputSize,
    int kBlockM,
    int kStages>
void launch_grouped_w4a16_typed(
    const void* hidden_states_ptr,
    const int32_t* token_indices_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const void* predequantized_weight_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    cudaStream_t stream) {
  constexpr int kNTiles = kOutputSize / kBlockN;
  grouped_w4a16_metadata_kernel<kNTiles, kBlockM><<<1, 1, 0, stream>>>(
      expert_offsets_ptr, expert_tile_offsets_ptr);

  constexpr int smem_bytes =
      grouped_w4a16_smem_bytes<kBlockM, kStages>();
  auto kernel = grouped_w4a16_kernel<
      kPredequantized, kIndexed, kInputSize, kOutputSize, kBlockM, kStages>;
  // Idempotent driver call; done per launch because a static initializer
  // cannot capture the template-dependent kernel pointer.
  cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      smem_bytes);

  const int64_t row_tile_upper_bound =
      (assignments + kBlockM - 1) / kBlockM + kNumExperts;
  const int64_t tile_upper_bound = row_tile_upper_bound * kNTiles;
  kernel<<<
      static_cast<unsigned>(tile_upper_bound), kThreads, smem_bytes,
      stream>>>(
      static_cast<const cute::half_t*>(hidden_states_ptr),
      token_indices_ptr,
      qweight_ptr,
      qzeros_ptr,
      static_cast<const cute::half_t*>(scales_ptr),
      static_cast<const cute::half_t*>(predequantized_weight_ptr),
      expert_offsets_ptr,
      expert_tile_offsets_ptr,
      output_ptr,
      assignments);
}

template <
    bool kPredequantized,
    bool kIndexed,
    int kInputSize,
    int kOutputSize,
    int kBlockM>
void launch_grouped_w4a16_m(
    const void* hidden_states_ptr,
    const int32_t* token_indices_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const void* predequantized_weight_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    cudaStream_t stream) {
  const int stages = grouped_w4a16_stages();
  if (stages == 1) {
    launch_grouped_w4a16_typed<
        kPredequantized, kIndexed, kInputSize, kOutputSize, kBlockM, 1>(
        hidden_states_ptr, token_indices_ptr, qweight_ptr, qzeros_ptr,
        scales_ptr, predequantized_weight_ptr, expert_offsets_ptr,
        expert_tile_offsets_ptr, output_ptr, assignments, stream);
  } else if (stages == 3) {
    launch_grouped_w4a16_typed<
        kPredequantized, kIndexed, kInputSize, kOutputSize, kBlockM, 3>(
        hidden_states_ptr, token_indices_ptr, qweight_ptr, qzeros_ptr,
        scales_ptr, predequantized_weight_ptr, expert_offsets_ptr,
        expert_tile_offsets_ptr, output_ptr, assignments, stream);
  } else {
    launch_grouped_w4a16_typed<
        kPredequantized, kIndexed, kInputSize, kOutputSize, kBlockM, 2>(
        hidden_states_ptr, token_indices_ptr, qweight_ptr, qzeros_ptr,
        scales_ptr, predequantized_weight_ptr, expert_offsets_ptr,
        expert_tile_offsets_ptr, output_ptr, assignments, stream);
  }
}

template <
    bool kPredequantized, bool kIndexed, int kInputSize, int kOutputSize>
void launch_grouped_w4a16(
    const void* hidden_states_ptr,
    const int32_t* token_indices_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const void* predequantized_weight_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    cudaStream_t stream) {
  if (assignments <= kDecodeM16MaxAssignments) {
    launch_grouped_w4a16_m<
        kPredequantized, kIndexed, kInputSize, kOutputSize, 16>(
        hidden_states_ptr, token_indices_ptr, qweight_ptr, qzeros_ptr,
        scales_ptr, predequantized_weight_ptr, expert_offsets_ptr,
        expert_tile_offsets_ptr, output_ptr, assignments, stream);
  } else {
    launch_grouped_w4a16_m<
        kPredequantized, kIndexed, kInputSize, kOutputSize, 64>(
        hidden_states_ptr, token_indices_ptr, qweight_ptr, qzeros_ptr,
        scales_ptr, predequantized_weight_ptr, expert_offsets_ptr,
        expert_tile_offsets_ptr, output_ptr, assignments, stream);
  }
}

}  // namespace

extern "C" void cutlass_grouped_w4a16_launch(
    const void* hidden_states_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const int32_t* g_idx_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  static_cast<void>(g_idx_ptr);  // Canonical mapping is validated in Python.
  launch_grouped_w4a16<false, false, 2048, 768>(
      hidden_states_ptr,
      nullptr,
      qweight_ptr,
      qzeros_ptr,
      scales_ptr,
      nullptr,
      expert_offsets_ptr,
      expert_tile_offsets_ptr,
      output_ptr,
      assignments,
      stream);
}

extern "C" void cutlass_grouped_w4a16_indexed_launch(
    const void* hidden_states_ptr,
    const int32_t* token_indices_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const int32_t* g_idx_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  static_cast<void>(g_idx_ptr);  // Canonical mapping is validated in Python.
  launch_grouped_w4a16<false, true, 2048, 768>(
      hidden_states_ptr,
      token_indices_ptr,
      qweight_ptr,
      qzeros_ptr,
      scales_ptr,
      nullptr,
      expert_offsets_ptr,
      expert_tile_offsets_ptr,
      output_ptr,
      assignments,
      stream);
}

extern "C" void cutlass_grouped_w4a16_down_launch(
    const void* hidden_states_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    const int32_t* g_idx_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  static_cast<void>(g_idx_ptr);  // Canonical mapping is validated in Python.
  launch_grouped_w4a16<false, false, 768, 2048>(
      hidden_states_ptr,
      nullptr,
      qweight_ptr,
      qzeros_ptr,
      scales_ptr,
      nullptr,
      expert_offsets_ptr,
      expert_tile_offsets_ptr,
      output_ptr,
      assignments,
      stream);
}

extern "C" void cutlass_grouped_w4a16_predequantized_launch(
    const void* hidden_states_ptr,
    const void* predequantized_weight_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* output_ptr,
    int64_t assignments,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  launch_grouped_w4a16<true, false, 2048, 768>(
      hidden_states_ptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      predequantized_weight_ptr,
      expert_offsets_ptr,
      expert_tile_offsets_ptr,
      output_ptr,
      assignments,
      stream);
}

extern "C" void cutlass_grouped_w4a16_gate_up_swiglu_staged_launch(
    const void* hidden_states_ptr,
    const int32_t* gate_qweight_ptr,
    const int32_t* gate_qzeros_ptr,
    const void* gate_scales_ptr,
    const int32_t* up_qweight_ptr,
    const int32_t* up_qzeros_ptr,
    const void* up_scales_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    float* gate_output_ptr,
    float* up_output_ptr,
    void* output_ptr,
    int64_t assignments,
    void* stream_ptr) {
  constexpr int kInputSize = 2048;
  constexpr int kOutputSize = 768;
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  const bool use_m16 = assignments <= kDecodeM16MaxAssignments;

  // Both projections share the M-tile decision; launch_grouped_w4a16_m
  // re-runs the (idempotent) metadata kernel for each call.
  auto launch_projection = [&](const int32_t* qweight,
                               const int32_t* qzeros,
                               const void* scales,
                               float* output) {
    if (use_m16) {
      launch_grouped_w4a16_m<false, false, kInputSize, kOutputSize, 16>(
          hidden_states_ptr, nullptr, qweight, qzeros, scales, nullptr,
          expert_offsets_ptr, expert_tile_offsets_ptr, output, assignments,
          stream);
    } else {
      launch_grouped_w4a16_m<false, false, kInputSize, kOutputSize, 64>(
          hidden_states_ptr, nullptr, qweight, qzeros, scales, nullptr,
          expert_offsets_ptr, expert_tile_offsets_ptr, output, assignments,
          stream);
    }
  };
  launch_projection(
      gate_qweight_ptr, gate_qzeros_ptr, gate_scales_ptr, gate_output_ptr);
  launch_projection(
      up_qweight_ptr, up_qzeros_ptr, up_scales_ptr, up_output_ptr);

  const int64_t vectors = assignments * kOutputSize / 4;
  const int64_t blocks =
      (vectors + kSwiGLUThreads - 1) / kSwiGLUThreads;
  moe_swiglu_kernel<<<
      static_cast<unsigned>(blocks), kSwiGLUThreads, 0, stream>>>(
      gate_output_ptr,
      up_output_ptr,
      static_cast<__half*>(output_ptr),
      vectors);
}

extern "C" void cutlass_moe_swiglu_launch(
    const float* gate_ptr,
    const float* up_ptr,
    void* output_ptr,
    int64_t elements,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  const int64_t vectors = elements / 4;
  const int64_t blocks =
      (vectors + kSwiGLUThreads - 1) / kSwiGLUThreads;
  moe_swiglu_kernel<<<
      static_cast<unsigned>(blocks), kSwiGLUThreads, 0, stream>>>(
      gate_ptr, up_ptr, static_cast<__half*>(output_ptr), vectors);
}
