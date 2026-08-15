// CuTe grouped W4A16 dequant GEMM for Qwen3-30B-A3B gate/up projections.
//
// Fixed V0 contract:
//   hidden_states  [assignments, 2048] FP16, stably grouped by expert
//   qweight        [128, 256, 768]      legacy GPTQ INT4 packed along K
//   qzeros         [128, 16, 96]        legacy GPTQ zero packed along N
//   scales         [128, 16, 768]       FP16, group size 128
//   g_idx          [128, 2048]          INT32
//   expert_offsets [129]                INT32
//   output         [assignments, 768]   FP32
//
// The packed layout and (raw_zero + 1) rule match quant_gemm/cutlass_w4a16.cu.
// A metadata kernel builds expert tile-prefix offsets entirely on the GPU.
// Main-kernel CTAs use a flat tile id and binary-search that prefix, avoiding
// both a device-to-host offsets sync and a max-M launch for every expert.
//
// V0 is correctness-first: dequantized FP16 weights and activations are staged
// in shared memory, then accumulated with CUDA cores in FP32. Tensor-core MMA
// and asynchronous staging are follow-up optimizations.

#include <cute/tensor.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kNumExperts = 128;
constexpr int kInputSize = 2048;
constexpr int kOutputSize = 768;
constexpr int kGroups = 16;
constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 128;
constexpr int kThreads = 256;
constexpr int kThreadTile = 4;
constexpr int kNTiles = kOutputSize / kBlockN;

static_assert(kInputSize / kGroups == kBlockK, "group size must be 128");
static_assert(kOutputSize % kBlockN == 0, "N tile must divide output size");
static_assert(
    (kBlockM / kThreadTile) * (kBlockN / kThreadTile) == kThreads,
    "thread tile mapping must cover a CTA output tile");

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

__global__ void grouped_w4a16_kernel(
    const __half* __restrict__ hidden_states_ptr,
    const int32_t* __restrict__ qweight_ptr,
    const int32_t* __restrict__ qzeros_ptr,
    const __half* __restrict__ scales_ptr,
    const int32_t* __restrict__ g_idx_ptr,
    const int32_t* __restrict__ expert_offsets_ptr,
    const int32_t* __restrict__ expert_tile_offsets_ptr,
    float* __restrict__ output_ptr,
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
  const int64_t row_begin =
      static_cast<int64_t>(expert_offsets_ptr[expert]);
  const int64_t row_end =
      static_cast<int64_t>(expert_offsets_ptr[expert + 1]);
  const int64_t bm0 = row_begin + static_cast<int64_t>(row_tile) * kBlockM;
  const int64_t bn0 = static_cast<int64_t>(col_tile) * kBlockN;
  const int tid = threadIdx.x;
  constexpr int kThreadCols = kBlockN / kThreadTile;
  const int tm = tid / kThreadCols;
  const int tn = tid % kThreadCols;

  auto hidden_states = make_tensor(
      make_gmem_ptr(hidden_states_ptr),
      make_layout(
          make_shape(assignments, int64_t(kInputSize)),
          make_stride(int64_t(kInputSize), int64_t(1))));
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
  auto g_idx = make_tensor(
      make_gmem_ptr(g_idx_ptr),
      make_layout(
          make_shape(int64_t(kNumExperts), int64_t(kInputSize)),
          make_stride(int64_t(kInputSize), int64_t(1))));
  auto output = make_tensor(
      make_gmem_ptr(output_ptr),
      make_layout(
          make_shape(assignments, int64_t(kOutputSize)),
          make_stride(int64_t(kOutputSize), int64_t(1))));

  __shared__ __half hidden_smem[kBlockM][kBlockK];
  __shared__ __half weight_smem[kBlockK][kBlockN];

  float accumulator[kThreadTile][kThreadTile];
  #pragma unroll
  for (int i = 0; i < kThreadTile; ++i) {
    #pragma unroll
    for (int j = 0; j < kThreadTile; ++j) {
      accumulator[i][j] = 0.0f;
    }
  }

  for (int kb = 0; kb < kInputSize; kb += kBlockK) {
    for (int linear = tid; linear < kBlockM * kBlockK; linear += kThreads) {
      const int local_m = linear / kBlockK;
      const int local_k = linear % kBlockK;
      const int64_t global_m = bm0 + local_m;
      hidden_smem[local_m][local_k] =
          global_m < row_end
              ? hidden_states(global_m, int64_t(kb + local_k))
              : __float2half(0.0f);
    }

    for (int linear = tid; linear < kBlockK * kBlockN; linear += kThreads) {
      const int local_k = linear / kBlockN;
      const int local_n = linear % kBlockN;
      const int global_k = kb + local_k;
      const int global_n = static_cast<int>(bn0) + local_n;
      const int32_t qword =
          qweight(expert, global_k / 8, global_n);
      const int qcode = (qword >> (4 * (global_k % 8))) & 0xF;
      const int group = g_idx(expert, global_k);
      const int32_t zword =
          qzeros(expert, group, global_n / 8);
      const int zero = ((zword >> (4 * (global_n % 8))) & 0xF) + 1;
      const float scale = __half2float(scales(expert, group, global_n));
      weight_smem[local_k][local_n] =
          __float2half(static_cast<float>(qcode - zero) * scale);
    }
    __syncthreads();

    for (int kk = 0; kk < kBlockK; ++kk) {
      float hidden_fragment[kThreadTile];
      float weight_fragment[kThreadTile];
      #pragma unroll
      for (int i = 0; i < kThreadTile; ++i) {
        hidden_fragment[i] =
            __half2float(hidden_smem[tm * kThreadTile + i][kk]);
      }
      #pragma unroll
      for (int j = 0; j < kThreadTile; ++j) {
        weight_fragment[j] =
            __half2float(weight_smem[kk][tn * kThreadTile + j]);
      }
      #pragma unroll
      for (int i = 0; i < kThreadTile; ++i) {
        #pragma unroll
        for (int j = 0; j < kThreadTile; ++j) {
          accumulator[i][j] += hidden_fragment[i] * weight_fragment[j];
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < kThreadTile; ++i) {
    #pragma unroll
    for (int j = 0; j < kThreadTile; ++j) {
      const int64_t global_m = bm0 + tm * kThreadTile + i;
      const int64_t global_n = bn0 + tn * kThreadTile + j;
      if (global_m < row_end) {
        output(global_m, global_n) = accumulator[i][j];
      }
    }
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
  grouped_w4a16_metadata_kernel<<<1, 1, 0, stream>>>(
      expert_offsets_ptr, expert_tile_offsets_ptr);

  const int64_t row_tile_upper_bound =
      (assignments + kBlockM - 1) / kBlockM + kNumExperts;
  const int64_t tile_upper_bound = row_tile_upper_bound * kNTiles;
  grouped_w4a16_kernel<<<
      static_cast<unsigned>(tile_upper_bound), kThreads, 0, stream>>>(
      static_cast<const __half*>(hidden_states_ptr),
      qweight_ptr,
      qzeros_ptr,
      static_cast<const __half*>(scales_ptr),
      g_idx_ptr,
      expert_offsets_ptr,
      expert_tile_offsets_ptr,
      output_ptr,
      assignments);
}
