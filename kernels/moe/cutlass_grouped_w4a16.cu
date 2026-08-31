// CuTe SM80 tensor-core grouped W4A16 GEMM for Qwen3 expert projections.
//
// Fixed shape contracts:
//   gate/up: K=2048, N=768,  G=16
//   down:    K=768,  N=2048, G=6
//   dense:   K=2048, N=4096 | K=2048, N=512 | K=4096, N=2048 (attention)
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
//
// V7 fixes a silent codegen defect in that staging: indexing the staged
// arrays by the runtime tile parity demoted them to local memory (ptxas
// reported a 144B stack frame), so since V4 every dequant re-read its
// source words through L1 instead of registers. The mainloop now advances
// two K tiles per iteration so both staging-buffer indices are compile-time
// literals and the arrays stay in registers. This also removes the V6
// stage-count template and its env override: the stage ablation had already
// fixed S=1, and pair unrolling is only exact for a single smem stage.
//
// The same kernel also serves dense (non-MoE) projections via the kDense
// template flag: a dense GEMM is the single-expert case, so the flag only
// skips the expert-offset metadata kernel and the binary search while the
// mainloop, staging, and tiling stay shared. The decode dense W4A16 path
// previously ran a latency-bound Triton kernel at ~0.2-1.4% of achievable
// bandwidth (see docs/kernel_notes/dense_w4a16_decode_bandwidth.md). Dense
// also stores its epilogue directly as FP16 (round-to-nearest, bit-identical
// to the .to(half) the model used to pay six direct_copy kernels per layer
// for), while the grouped path keeps FP32 outputs for the SwiGLU stage.
//
// Dense launches may also split K across blockIdx.y: each split computes a
// partial accumulator over its K span into a [splits, M, N] fp32 buffer and
// a small reduction kernel sums them in fixed split order (deterministic,
// unlike atomicAdd). The launcher sizes the split count so a decode
// projection fills the SMs instead of leaving e.g. kv_proj's four column
// tiles stranded on four CTAs; with kDense == false the split span folds
// back to the compile-time full-K loop.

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
template <int kBlockM>
constexpr int grouped_w4a16_smem_bytes() {
  return (kBlockM * kBlockK + kBlockN * kBlockK) * 2;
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
    bool kDense,
    bool kOutputHalf,
    bool kPredequantized,
    bool kIndexed,
    int kInputSize,
    int kOutputSize,
    int kBlockM>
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
  constexpr int kValuesPerPackedWord = 8;
  constexpr int kVectorsPerRow = kBlockK / kValuesPerPackedWord;
  constexpr int kPackedRows = kBlockK / kValuesPerPackedWord;
  static_assert(kInputSize % kGroupSize == 0, "K must use group size 128");
  static_assert(kOutputSize % kBlockN == 0, "N tile must divide output size");
  static_assert(kBlockM == 64 || kBlockM == 16, "unsupported M tile");
  static_assert(
      kInputSize % (2 * kBlockK) == 0,
      "pair-unrolled mainloop requires an even K tile count");
  using TiledMma = GroupedTiledMma<kBlockM>;

  const int32_t tile = static_cast<int32_t>(blockIdx.x);
  // Dense mode runs the identical mainloop as a single-expert grouped GEMM:
  // the launch grid already covers exactly cdiv(M, kBlockM) * kNTiles tiles,
  // so the expert metadata and binary search are skipped entirely.
  int expert = 0;
  int32_t local_tile = tile;
  int64_t row_begin = 0;
  int64_t row_end = assignments;
  if constexpr (!kDense) {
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
    expert = low;
    local_tile = tile - expert_tile_offsets_ptr[expert];
    row_begin = static_cast<int64_t>(expert_offsets_ptr[expert]);
    row_end = static_cast<int64_t>(expert_offsets_ptr[expert + 1]);
  }
  const int32_t row_tile = local_tile / kNTiles;
  const int32_t col_tile = local_tile % kNTiles;
  const int64_t bm0 = row_begin + static_cast<int64_t>(row_tile) * kBlockM;
  const int64_t bn0 = static_cast<int64_t>(col_tile) * kBlockN;
  const int tid = threadIdx.x;
  // Split-K span for dense launches (blockIdx.y); with kDense == false the
  // expressions fold to the compile-time full-K bounds, so the grouped path
  // keeps its constant loop trip counts.
  const int k_span =
      kDense ? kInputSize / static_cast<int>(gridDim.y) : kInputSize;
  const int k_begin = kDense ? static_cast<int>(blockIdx.y) * k_span : 0;
  const int k_end = k_begin + k_span;
  const int64_t split_row =
      static_cast<int64_t>(blockIdx.y) * assignments;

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
  // kOutputHalf stores the epilogue as FP16 (round-to-nearest, bit-identical
  // to the .to(half) the model used to pay direct_copy kernels for); the
  // FP32 flavor serves the grouped path (SwiGLU reads gate/up as float) and
  // dense split-K partials before the reduction converts them.
  using OutputElement =
      cute::conditional_t<kOutputHalf, cute::half_t, float>;
  auto output = make_tensor(
      make_gmem_ptr(reinterpret_cast<OutputElement*>(output_ptr)),
      make_layout(
          make_shape(
              static_cast<int64_t>(gridDim.y) * assignments,
              int64_t(kOutputSize)),
          make_stride(int64_t(kOutputSize), int64_t(1))));

  // Dynamic shared memory holds one swizzled K-major operand tile pair. The
  // Swizzle<3,3,3> atom matches the sgemm_sm80 tutorial: it removes the
  // LDSM bank conflicts of a plain 128-half (256B) row stride.
  extern __shared__ __align__(16) char dynamic_smem[];
  auto swizzle_atom = composition(
      Swizzle<3, 3, 3>{},
      Layout<Shape<_8, Shape<_8, _8>>, Stride<_8, Stride<_1, _64>>>{});
  auto sA = make_tensor(
      make_smem_ptr(reinterpret_cast<cute::half_t*>(dynamic_smem)),
      tile_to_shape(swizzle_atom, Shape<Int<kBlockM>, _128>{}));
  auto sB = make_tensor(
      make_smem_ptr(
          reinterpret_cast<cute::half_t*>(dynamic_smem) +
          cute::cosize_v<decltype(sA.layout())>),
      tile_to_shape(swizzle_atom, Shape<_128, _128>{}));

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
  Tensor tXsA = s2r_thr_copy_a.partition_S(sA);  // (CPY,MMA_M,MMA_K)
  Tensor tXsB = s2r_thr_copy_b.partition_S(sB);  // (CPY,MMA_N,MMA_K)
  Tensor tCrA = thr_mma.partition_fragment_A(sA);
  Tensor tCrB = thr_mma.partition_fragment_B(sB);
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

  auto stage_activations = [&](int kb) {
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
      auto destination = reinterpret_cast<uint4*>(&sA(local_m, local_k));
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

  auto stage_weight_dequant = [&](int buffer) {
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
            reinterpret_cast<uint4*>(&sB(local_n, packed_k * 8));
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
            reinterpret_cast<uint4*>(&sB(local_n, packed_k * 8));
        *destination = packed_weight;
      }
    }
  };

  // Prologue: stage the split's first tile, then put the second tile's
  // weight loads in flight so their latency hides behind the first MMA.
  stage_weight_loads(k_begin, 0);
  stage_activations(k_begin);
  stage_weight_dequant(0);
  if (k_end - k_begin > kBlockK) {
    stage_weight_loads(k_begin + kBlockK, 1);
  }
  cp_async_wait<0>();
  __syncthreads();

  auto consume_tile = [&]() {
    // Consume: LDSM shared->register with per-k-atom prefetch, then MMA.
    constexpr int kAtomCount = kBlockK / 16;
    copy(s2r_copy_a, tXsA(_, _, Int<0>{}), tXrA(_, _, Int<0>{}));
    copy(s2r_copy_b, tXsB(_, _, Int<0>{}), tXrB(_, _, Int<0>{}));
    CUTE_UNROLL
    for (int k_atom = 0; k_atom < kAtomCount; ++k_atom) {
      if (k_atom + 1 < kAtomCount) {
        copy(s2r_copy_a, tXsA(_, _, k_atom + 1), tXrA(_, _, k_atom + 1));
        copy(s2r_copy_b, tXsB(_, _, k_atom + 1), tXrB(_, _, k_atom + 1));
      }
      cute::gemm(
          tiled_mma,
          tCrA(_, _, k_atom),
          tCrB(_, _, k_atom),
          accumulator);
    }
  };

  // The mainloop advances two tiles per iteration so every staging-buffer
  // index below is a compile-time literal: with the runtime tile parity of
  // V4-V6 the staged arrays were demoted to local memory and every dequant
  // re-read its words through L1. Both supported K values have an even tile
  // count, so no tail iteration is needed.
  CUTE_NO_UNROLL
  for (int kb = k_begin; kb < k_end; kb += 2 * kBlockK) {
    // Even tile: consume the shared stage, then produce the next tile from
    // buffer 1 while refilling buffer 0 with the tile-after-next's words.
    // The produce-step barrier guards the single smem stage the consume has
    // just emptied (the V6 S=1 rule).
    cp_async_wait<0>();
    __syncthreads();
    consume_tile();
    if (kb + kBlockK < k_end) {
      __syncthreads();
      stage_activations(kb + kBlockK);
      stage_weight_dequant(1);
      if (kb + 2 * kBlockK < k_end) {
        stage_weight_loads(kb + 2 * kBlockK, 0);
      }
    }

    // Odd tile: the same step with the two staging buffers swapped.
    cp_async_wait<0>();
    __syncthreads();
    consume_tile();
    if (kb + 2 * kBlockK < k_end) {
      __syncthreads();
      stage_activations(kb + 2 * kBlockK);
      stage_weight_dequant(0);
      if (kb + 3 * kBlockK < k_end) {
        stage_weight_loads(kb + 3 * kBlockK, 1);
      }
    }
  }

  CUTE_UNROLL
  for (int i = 0; i < size(accumulator); ++i) {
    const auto coordinate = c_coordinates(i);
    const int64_t global_m = bm0 + get<0>(coordinate);
    const int64_t global_n_out = bn0 + get<1>(coordinate);
    if (global_m < row_end) {
      output(split_row + global_m, global_n_out) =
          OutputElement(accumulator(i));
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


template <
    bool kPredequantized,
    bool kIndexed,
    int kInputSize,
    int kOutputSize,
    int kBlockM,
    bool kOutputHalf = false>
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
    cudaStream_t stream,
    bool launch_metadata = true) {
  constexpr int kNTiles = kOutputSize / kBlockN;
  // The staged gate/up entry shares one metadata build between both
  // projections (identical shape and offsets), so the second launch skips it.
  if (launch_metadata) {
    grouped_w4a16_metadata_kernel<kNTiles, kBlockM><<<1, 1, 0, stream>>>(
        expert_offsets_ptr, expert_tile_offsets_ptr);
  }

  constexpr int smem_bytes = grouped_w4a16_smem_bytes<kBlockM>();
  auto kernel = grouped_w4a16_kernel<
      false, kOutputHalf, kPredequantized, kIndexed, kInputSize, kOutputSize,
      kBlockM>;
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
    int kBlockM,
    bool kOutputHalf = false>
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
    cudaStream_t stream,
    bool launch_metadata = true) {
  launch_grouped_w4a16_typed<
      kPredequantized, kIndexed, kInputSize, kOutputSize, kBlockM,
      kOutputHalf>(
      hidden_states_ptr, token_indices_ptr, qweight_ptr, qzeros_ptr,
      scales_ptr, predequantized_weight_ptr, expert_offsets_ptr,
      expert_tile_offsets_ptr, output_ptr, assignments, stream,
      launch_metadata);
}

template <
    bool kPredequantized,
    bool kIndexed,
    int kInputSize,
    int kOutputSize,
    bool kOutputHalf = false>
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
        kPredequantized, kIndexed, kInputSize, kOutputSize, 16, kOutputHalf>(
        hidden_states_ptr, token_indices_ptr, qweight_ptr, qzeros_ptr,
        scales_ptr, predequantized_weight_ptr, expert_offsets_ptr,
        expert_tile_offsets_ptr, output_ptr, assignments, stream);
  } else {
    launch_grouped_w4a16_m<
        kPredequantized, kIndexed, kInputSize, kOutputSize, 64, kOutputHalf>(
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
  // The down epilogue stores FP16 directly: the model consumed
  // .to(half) of the fp32 output anyway (same round-to-nearest), and the
  // saved direct_copy showed up in the decode step kernel breakdown.
  launch_grouped_w4a16<false, false, 768, 2048, true>(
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

__global__ void dense_w4a16_split_reduce_kernel(
    const float* __restrict__ partials_ptr,
    cute::half_t* __restrict__ output_ptr,
    int64_t vectors_per_split,
    int splits) {
  const int64_t vector =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vector >= vectors_per_split) {
    return;
  }
  const float4* partial_vectors =
      reinterpret_cast<const float4*>(partials_ptr);
  float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  // Fixed ascending split order keeps the sum bit-deterministic, which the
  // CUDA-graph exact-replay gates rely on (atomicAdd would not).
  for (int split = 0; split < splits; ++split) {
    const float4 partial =
        partial_vectors[split * vectors_per_split + vector];
    total.x += partial.x;
    total.y += partial.y;
    total.z += partial.z;
    total.w += partial.w;
  }
  // Round-to-nearest halves: bit-identical to the .to(half) this replaces.
  __half2* output_pairs = reinterpret_cast<__half2*>(output_ptr);
  output_pairs[vector * 2] = __floats2half2_rn(total.x, total.y);
  output_pairs[vector * 2 + 1] = __floats2half2_rn(total.z, total.w);
}

template <int kInputSize, int kOutputSize>
void launch_grouped_w4a16_dense(
    const void* hidden_states_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    float* output_ptr,
    float* partials_ptr,
    int64_t assignments,
    int64_t splits,
    cudaStream_t stream) {
  // Decode dense wants the 16-row tile (sparse rows, weights read once),
  // but prefill row tiles re-stream every weight column strip. The
  // measured crossover (A800 sweep, 12 points, no contradictions): switch
  // to the 64-row tile only once it still yields enough CTAs to fill the
  // SMs — ceil(M/64) * kNTiles >= 48. Wide-N projections (q/o) cross at
  // M=128/256; kv_proj (4 N-tiles) stays on M16 where its extra row tiles
  // are the only parallelism. The env forces the legacy flat threshold
  // for A/B (0 = always M64, huge = always M16).
  constexpr int kNTiles = kOutputSize / kBlockN;
  const char* m16_env = std::getenv("CUTLASS_GROUPED_W4A16_DENSE_M16_MAX");
  const int64_t row_tiles_m64 = (assignments + 63) / 64;
  const bool use_m16 =
      m16_env != nullptr
          ? assignments <= (std::atol(m16_env) >= 0
                                ? std::atol(m16_env)
                                : static_cast<long>(kDecodeM16MaxAssignments))
          : row_tiles_m64 * kNTiles < 48;
  constexpr int smem_bytes_m16 = grouped_w4a16_smem_bytes<16>();
  constexpr int smem_bytes_m64 = grouped_w4a16_smem_bytes<64>();
  // The direct kernels store FP16 in the epilogue; the partials kernels
  // keep FP32 planes that the deterministic reduction converts afterwards.
  auto kernel_m16_direct = grouped_w4a16_kernel<
      true, true, false, false, kInputSize, kOutputSize, 16>;
  auto kernel_m64_direct = grouped_w4a16_kernel<
      true, true, false, false, kInputSize, kOutputSize, 64>;
  auto kernel_m16_partials = grouped_w4a16_kernel<
      true, false, false, false, kInputSize, kOutputSize, 16>;
  auto kernel_m64_partials = grouped_w4a16_kernel<
      true, false, false, false, kInputSize, kOutputSize, 64>;
  // Idempotent driver calls; done per launch because a static initializer
  // cannot capture the template-dependent kernel pointers.
  cudaFuncSetAttribute(
      kernel_m16_direct,
      cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_m16);
  cudaFuncSetAttribute(
      kernel_m64_direct,
      cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_m64);
  cudaFuncSetAttribute(
      kernel_m16_partials,
      cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_m16);
  cudaFuncSetAttribute(
      kernel_m64_partials,
      cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes_m64);

  if (splits > 1) {
    // Each K split writes its own [M, N] plane of the partials buffer; the
    // pairwise-unrolled mainloop needs every span to stay tile-aligned.
    if (kInputSize % (splits * 2 * kBlockK) != 0) {
      splits = 1;
    }
  }
  if (use_m16) {
    const int64_t row_tiles = (assignments + 16 - 1) / 16;
    const dim3 grid(
        static_cast<unsigned>(row_tiles * kNTiles),
        static_cast<unsigned>(splits));
    if (splits > 1) {
      kernel_m16_partials<<<grid, kThreads, smem_bytes_m16, stream>>>(
          static_cast<const cute::half_t*>(hidden_states_ptr),
          nullptr,
          qweight_ptr,
          qzeros_ptr,
          static_cast<const cute::half_t*>(scales_ptr),
          nullptr,
          nullptr,
          nullptr,
          partials_ptr,
          assignments);
    } else {
      kernel_m16_direct<<<grid, kThreads, smem_bytes_m16, stream>>>(
          static_cast<const cute::half_t*>(hidden_states_ptr),
          nullptr,
          qweight_ptr,
          qzeros_ptr,
          static_cast<const cute::half_t*>(scales_ptr),
          nullptr,
          nullptr,
          nullptr,
          output_ptr,
          assignments);
    }
  } else {
    const int64_t row_tiles_m64 = (assignments + 64 - 1) / 64;
    const dim3 grid(
        static_cast<unsigned>(row_tiles_m64 * kNTiles),
        static_cast<unsigned>(splits));
    if (splits > 1) {
      kernel_m64_partials<<<grid, kThreads, smem_bytes_m64, stream>>>(
          static_cast<const cute::half_t*>(hidden_states_ptr),
          nullptr,
          qweight_ptr,
          qzeros_ptr,
          static_cast<const cute::half_t*>(scales_ptr),
          nullptr,
          nullptr,
          nullptr,
          partials_ptr,
          assignments);
    } else {
      kernel_m64_direct<<<grid, kThreads, smem_bytes_m64, stream>>>(
          static_cast<const cute::half_t*>(hidden_states_ptr),
          nullptr,
          qweight_ptr,
          qzeros_ptr,
          static_cast<const cute::half_t*>(scales_ptr),
          nullptr,
          nullptr,
          nullptr,
          output_ptr,
          assignments);
    }
  }
  if (splits > 1) {
    constexpr int kReduceThreads = 256;
    const int64_t vectors = assignments * kOutputSize / 4;
    const int64_t blocks =
        (vectors + kReduceThreads - 1) / kReduceThreads;
    dense_w4a16_split_reduce_kernel<<<
        static_cast<unsigned>(blocks), kReduceThreads, 0, stream>>>(
        partials_ptr,
        reinterpret_cast<cute::half_t*>(output_ptr),
        vectors,
        static_cast<int>(splits));
  }
}

extern "C" void cutlass_grouped_w4a16_dense_launch(
    const void* hidden_states_ptr,
    const int32_t* qweight_ptr,
    const int32_t* qzeros_ptr,
    const void* scales_ptr,
    float* output_ptr,
    float* partials_ptr,
    int64_t assignments,
    int64_t input_size,
    int64_t output_size,
    int64_t splits,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  // The torch wrapper rejects every other shape before reaching this entry.
  if (input_size == 2048 && output_size == 4096) {
    launch_grouped_w4a16_dense<2048, 4096>(
        hidden_states_ptr, qweight_ptr, qzeros_ptr, scales_ptr, output_ptr,
        partials_ptr, assignments, splits, stream);
  } else if (input_size == 2048 && output_size == 512) {
    launch_grouped_w4a16_dense<2048, 512>(
        hidden_states_ptr, qweight_ptr, qzeros_ptr, scales_ptr, output_ptr,
        partials_ptr, assignments, splits, stream);
  } else if (input_size == 4096 && output_size == 2048) {
    launch_grouped_w4a16_dense<4096, 2048>(
        hidden_states_ptr, qweight_ptr, qzeros_ptr, scales_ptr, output_ptr,
        partials_ptr, assignments, splits, stream);
  }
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

  // Both projections share the M-tile decision AND one metadata build (the
  // shapes and expert offsets are identical), so only the gate launch runs
  // the metadata kernel; the up launch reuses the prefix it wrote.
  auto launch_projection = [&](const int32_t* qweight,
                               const int32_t* qzeros,
                               const void* scales,
                               float* output,
                               bool launch_metadata) {
    if (use_m16) {
      launch_grouped_w4a16_m<false, false, kInputSize, kOutputSize, 16>(
          hidden_states_ptr, nullptr, qweight, qzeros, scales, nullptr,
          expert_offsets_ptr, expert_tile_offsets_ptr, output, assignments,
          stream, launch_metadata);
    } else {
      launch_grouped_w4a16_m<false, false, kInputSize, kOutputSize, 64>(
          hidden_states_ptr, nullptr, qweight, qzeros, scales, nullptr,
          expert_offsets_ptr, expert_tile_offsets_ptr, output, assignments,
          stream, launch_metadata);
    }
  };
  launch_projection(
      gate_qweight_ptr, gate_qzeros_ptr, gate_scales_ptr, gate_output_ptr,
      true);
  launch_projection(
      up_qweight_ptr, up_qzeros_ptr, up_scales_ptr, up_output_ptr, false);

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
