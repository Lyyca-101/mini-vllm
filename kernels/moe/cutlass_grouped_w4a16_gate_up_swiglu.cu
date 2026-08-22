// Fused Qwen3-MoE grouped GPTQ W4A16 gate/up + SwiGLU CuTe V0.
//
// A CTA owns one [64, 128] output tile. It computes the complete gate tile,
// keeps that FP32 tile in shared memory, reuses the same accumulator and
// shared staging buffers for the up projection, then writes FP16 SwiGLU.
// This avoids two FP32 global intermediates without doubling accumulator
// registers. The tradeoff is 80 KiB dynamic shared memory per CTA.

#include <cute/tensor.hpp>
#include <cute/algorithm/cooperative_gemm.hpp>
#include <cute/arch/copy_sm80.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kNumExperts = 128;
constexpr int kInputSize = 2048;
constexpr int kOutputSize = 768;
constexpr int kGroupSize = 128;
constexpr int kGroups = kInputSize / kGroupSize;
constexpr int kBlockM = 64;
constexpr int kBlockN = 128;
constexpr int kBlockK = 128;
constexpr int kThreads = 128;
constexpr int kNTiles = kOutputSize / kBlockN;

constexpr int kHiddenElements = kBlockM * kBlockK;
constexpr int kWeightElements = kBlockK * kBlockN;
constexpr int kGateElements = kBlockM * kBlockN;
constexpr int kHiddenBytes = kHiddenElements * sizeof(cute::half_t);
constexpr int kWeightBytes = kWeightElements * sizeof(cute::half_t);
constexpr int kGateBytes = kGateElements * sizeof(float);
constexpr int kSharedBytes = kHiddenBytes + kWeightBytes + kGateBytes;

using TiledMma = cute::TiledMMA<
    cute::MMA_Atom<cute::SM80_16x8x16_F32F16F16F32_TN>,
    cute::Layout<
        cute::Shape<cute::_2, cute::_2, cute::_1>,
        cute::Stride<cute::_1, cute::_2, cute::_0>>,
    cute::Tile<cute::_32, cute::_16, cute::_16>>;
using HiddenSmemLayout = cute::Layout<
    cute::Shape<cute::_64, cute::_128>,
    cute::Stride<cute::_128, cute::_1>>;
using WeightSmemLayout = cute::Layout<
    cute::Shape<cute::_128, cute::_128>,
    cute::Stride<cute::_128, cute::_1>>;

static_assert(cute::size(TiledMma{}) == kThreads, "MMA thread mismatch");
static_assert(kSharedBytes == 80 * 1024, "unexpected shared footprint");

__device__ __forceinline__ float silu(float value) {
  return value / (1.0f + __expf(-value));
}

__global__ void fused_gate_up_swiglu_metadata_kernel(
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

__global__ void fused_gate_up_swiglu_kernel(
    const cute::half_t* __restrict__ hidden_states_ptr,
    const int32_t* __restrict__ gate_qweight_ptr,
    const int32_t* __restrict__ gate_qzeros_ptr,
    const cute::half_t* __restrict__ gate_scales_ptr,
    const int32_t* __restrict__ up_qweight_ptr,
    const int32_t* __restrict__ up_qzeros_ptr,
    const cute::half_t* __restrict__ up_scales_ptr,
    const int32_t* __restrict__ expert_offsets_ptr,
    const int32_t* __restrict__ expert_tile_offsets_ptr,
    __half* __restrict__ output_ptr,
    int64_t assignments) {
  using namespace cute;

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
  const int64_t row_begin = expert_offsets_ptr[expert];
  const int64_t row_end = expert_offsets_ptr[expert + 1];
  const int64_t bm0 = row_begin + int64_t(row_tile) * kBlockM;
  const int64_t bn0 = int64_t(col_tile) * kBlockN;
  const int tid = threadIdx.x;

  extern __shared__ __align__(16) unsigned char shared_bytes[];
  auto hidden_storage =
      reinterpret_cast<cute::half_t*>(shared_bytes);
  auto weight_storage = reinterpret_cast<cute::half_t*>(
      shared_bytes + kHiddenBytes);
  auto gate_storage = reinterpret_cast<float*>(
      shared_bytes + kHiddenBytes + kWeightBytes);
  auto hidden_smem =
      make_tensor(make_smem_ptr(hidden_storage), HiddenSmemLayout{});
  auto weight_smem =
      make_tensor(make_smem_ptr(weight_storage), WeightSmemLayout{});

  TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tid);
  auto c_identity = make_identity_tensor(Shape<_64, _128>{});
  auto c_coordinates = thr_mma.partition_C(c_identity);
  auto accumulator = thr_mma.make_fragment_C(c_coordinates);

  for (int projection = 0; projection < 2; ++projection) {
    const int32_t* qweight_ptr = projection == 0
        ? gate_qweight_ptr
        : up_qweight_ptr;
    const int32_t* qzeros_ptr = projection == 0
        ? gate_qzeros_ptr
        : up_qzeros_ptr;
    const cute::half_t* scales_ptr = projection == 0
        ? gate_scales_ptr
        : up_scales_ptr;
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

    clear(accumulator);
    for (int kb = 0; kb < kInputSize; kb += kBlockK) {
      constexpr int kValuesPerPackedWord = 8;
      constexpr int kVectorsPerRow =
          kBlockK / kValuesPerPackedWord;
      for (int vector = tid; vector < kBlockM * kVectorsPerRow;
           vector += kThreads) {
        const int local_m = vector / kVectorsPerRow;
        const int local_k =
            (vector % kVectorsPerRow) * kValuesPerPackedWord;
        const int64_t global_m = bm0 + local_m;
        const bool valid = global_m < row_end;
        const int64_t safe_m = valid ? global_m : row_begin;
        const auto source = reinterpret_cast<const uint4*>(
            hidden_states_ptr + safe_m * kInputSize + kb + local_k);
        auto destination = reinterpret_cast<uint4*>(
            hidden_storage + local_m * kBlockK + local_k);
        cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint4>::copy(
            *source, *destination, valid);
      }
      cute::cp_async_fence();

      const int group = kb / kBlockK;
      constexpr int kPackedRows = kBlockK / kValuesPerPackedWord;
      const int local_n = tid;
      const int global_n = static_cast<int>(bn0) + local_n;
      const int32_t zword = qzeros(expert, group, global_n / 8);
      const int zero =
          ((zword >> (4 * (global_n % 8))) & 0xF) + 1;
      const float scale =
          static_cast<float>(scales(expert, group, global_n));
      for (int packed_k = 0; packed_k < kPackedRows; ++packed_k) {
        const int global_k = kb + packed_k * kValuesPerPackedWord;
        const int32_t qword =
            qweight(expert, global_k / kValuesPerPackedWord, global_n);
        uint4 packed_weight = make_uint4(0, 0, 0, 0);
        auto unpacked_weight = reinterpret_cast<__half*>(&packed_weight);
        #pragma unroll
        for (int value_index = 0; value_index < kValuesPerPackedWord;
             ++value_index) {
          const int qcode = (qword >> (4 * value_index)) & 0xF;
          unpacked_weight[value_index] = __float2half_rn(
              float(qcode - zero) * scale);
        }
        auto destination = reinterpret_cast<uint4*>(
            weight_storage + local_n * kBlockK +
            packed_k * kValuesPerPackedWord);
        *destination = packed_weight;
      }

      cute::cp_async_wait<0>();
      __syncthreads();
      cooperative_gemm(
          tid,
          tiled_mma,
          hidden_smem,
          weight_smem,
          accumulator,
          identity{},
          identity{},
          SM75_U32x4_LDSM_N{},
          SM75_U32x2_LDSM_N{});
      __syncthreads();
    }

    CUTE_UNROLL
    for (int i = 0; i < size(accumulator); ++i) {
      const auto coordinate = c_coordinates(i);
      const int local_m = static_cast<int>(get<0>(coordinate));
      const int local_n = static_cast<int>(get<1>(coordinate));
      const int64_t global_m = bm0 + local_m;
      if (global_m >= row_end) {
        continue;
      }
      if (projection == 0) {
        gate_storage[local_m * kBlockN + local_n] = accumulator(i);
      } else {
        const int64_t global_n = bn0 + local_n;
        const float gate = gate_storage[local_m * kBlockN + local_n];
        output_ptr[global_m * kOutputSize + global_n] =
            __float2half_rn(silu(gate) * accumulator(i));
      }
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" void cutlass_grouped_w4a16_gate_up_swiglu_launch(
    const void* hidden_states_ptr,
    const int32_t* gate_qweight_ptr,
    const int32_t* gate_qzeros_ptr,
    const void* gate_scales_ptr,
    const int32_t* up_qweight_ptr,
    const int32_t* up_qzeros_ptr,
    const void* up_scales_ptr,
    const int32_t* expert_offsets_ptr,
    int32_t* expert_tile_offsets_ptr,
    void* output_ptr,
    int64_t assignments,
    void* stream_ptr) {
  static bool shared_attribute_configured = false;
  if (!shared_attribute_configured) {
    cudaFuncSetAttribute(
        fused_gate_up_swiglu_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedBytes);
    shared_attribute_configured = true;
  }

  auto stream = static_cast<cudaStream_t>(stream_ptr);
  fused_gate_up_swiglu_metadata_kernel<<<1, 1, 0, stream>>>(
      expert_offsets_ptr, expert_tile_offsets_ptr);
  const int64_t row_tile_upper_bound =
      (assignments + kBlockM - 1) / kBlockM + kNumExperts;
  const int64_t tile_upper_bound = row_tile_upper_bound * kNTiles;
  fused_gate_up_swiglu_kernel<<<
      static_cast<unsigned>(tile_upper_bound),
      kThreads,
      kSharedBytes,
      stream>>>(
      static_cast<const cute::half_t*>(hidden_states_ptr),
      gate_qweight_ptr,
      gate_qzeros_ptr,
      static_cast<const cute::half_t*>(gate_scales_ptr),
      up_qweight_ptr,
      up_qzeros_ptr,
      static_cast<const cute::half_t*>(up_scales_ptr),
      expert_offsets_ptr,
      expert_tile_offsets_ptr,
      static_cast<__half*>(output_ptr),
      assignments);
}
