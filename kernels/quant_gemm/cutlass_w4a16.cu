// CuTe W4A16 (legacy GPTQ INT4 weight, FP16 activation) dequant GEMM kernel.
//
// Computes  C[M,N] = X[M,K] @ dequant(B[K,N])  in FP32, fusing the INT4
// unpack + group-wise dequant with the matmul so the full FP weight B is
// never materialized. This is the CuTe counterpart of triton_w4a16.py and
// MUST match the same legacy-AutoGPTQ packed-layout contract:
//
//   qweight : int32 [K/8, N], 8 INT4 codes per int32 packed along K,
//             nibble for row k at bit 4*(k%8), LSB-first.
//   qzeros  : int32 [G, N/8], 8 raw zero codes per int32 packed along N,
//             nibble for col n at bit 4*(n%8), LSB-first.
//   scales  : fp16  [G, N].
//   g_idx   : int32 [K], group = g_idx[k] in [0, G).
//   dequant : W[k,n] = (q_code[k,n] - (raw_zero[group,n] + 1)) * scale[group,n]
//             (the +1 is the legacy GPTQ quirk; no 0xF wraparound after it).
//
// V0 supports FP16 activation/scale only (matches the Triton V0 scope).
// Conversions use __half2float/__float2half (not static_cast) because the
// torch build defines __CUDA_NO_HALF_CONVERSIONS__.
//
// This translation unit intentionally includes ONLY CuTe/CUDA headers (no
// torch/extension.h) to keep the compile-unit memory footprint low; the
// torch binding lives in cutlass_w4a16_wrapper.cpp and calls the extern "C"
// launcher below.
//
// Design notes (V0, correctness-first):
//   * gmem tensors are described with CuTe Layout/Tensor so all index math is
//     expressed by the layout and statically checkable.
//   * One CTA computes a [BM, BN] output tile; x and the dequantized weight
//     tile are staged in shared memory; each thread owns a 4x4 sub-tile of the
//     accumulator and sums the full K reduction for its elements.
//   * BK == group_size (128) so each K step crosses exactly one group.
//   * No tensor-core mma yet (V0); a TiledMma upgrade is a follow-up.

#include <cute/tensor.hpp>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 128;   // == group_size, aligns group boundaries
constexpr int kThreads = 256;
constexpr int kTile = 4;       // each thread owns a kTile x kTile acc sub-tile
static_assert(kBlockM % kTile == 0 && kBlockN % kTile == 0, "tile mismatch");
static_assert((kBlockM / kTile) * (kBlockN / kTile) == kThreads,
              "thread count must equal number of acc sub-tiles");

inline __device__ __host__ int64_t cdiv_i64(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

__global__ void w4a16_gptq_cutlass_kernel(
    const __half* __restrict__ x_ptr,
    const int32_t* __restrict__ qweight_ptr,
    const int32_t* __restrict__ qzeros_ptr,
    const __half* __restrict__ scales_ptr,
    const int32_t* __restrict__ g_idx_ptr,
    float* __restrict__ out_ptr,
    int64_t M, int64_t N, int64_t K, int64_t G) {
  using namespace cute;
  const int64_t bm0 = static_cast<int64_t>(blockIdx.x) * kBlockM;
  const int64_t bn0 = static_cast<int64_t>(blockIdx.y) * kBlockN;
  const int tid = threadIdx.x;
  constexpr int kTN = kBlockN / kTile;   // sub-tile cols
  const int tm = tid / kTN;
  const int tn = tid % kTN;

  // CuTe gmem tensors with dynamic (runtime) layouts. Indexing is owned by
  // the layout, which keeps the dequant/gather math readable and verifiable.
  auto x_gmem = make_tensor(
      make_gmem_ptr(x_ptr),
      make_layout(make_shape(M, K), make_stride(K, int64_t(1))));
  auto qw_gmem = make_tensor(
      make_gmem_ptr(qweight_ptr),
      make_layout(make_shape(K / 8, N), make_stride(N, int64_t(1))));
  auto qz_gmem = make_tensor(
      make_gmem_ptr(qzeros_ptr),
      make_layout(make_shape(G, N / 8), make_stride(N / 8, int64_t(1))));
  auto sc_gmem = make_tensor(
      make_gmem_ptr(scales_ptr),
      make_layout(make_shape(G, N), make_stride(N, int64_t(1))));
  auto out_gmem = make_tensor(
      make_gmem_ptr(out_ptr),
      make_layout(make_shape(M, N), make_stride(N, int64_t(1))));
  auto gidx_gmem = make_tensor(
      make_gmem_ptr(g_idx_ptr),
      make_layout(make_shape(K), make_stride(int64_t(1))));

  __shared__ __half x_smem[kBlockM][kBlockK];
  __shared__ __half w_smem[kBlockK][kBlockN];

  float acc[kTile][kTile];
  #pragma unroll
  for (int i = 0; i < kTile; ++i)
    #pragma unroll
    for (int j = 0; j < kTile; ++j) acc[i][j] = 0.0f;

  for (int64_t kb = 0; kb < K; kb += kBlockK) {
    // Cooperative load of the X tile [kBlockM, kBlockK]. Rows past M are
    // zeroed so out-of-range rows contribute nothing to the accumulator.
    for (int li = tid; li < kBlockM * kBlockK; li += kThreads) {
      const int lm = li / kBlockK;
      const int lk = li % kBlockK;
      const int64_t gm = bm0 + lm;
      const int64_t gk = kb + lk;
      x_smem[lm][lk] = (gm < M) ? x_gmem(gm, gk) : __float2half(0.0f);
    }

    // Cooperative dequant of the weight tile [kBlockK, kBlockN]. Each element
    // reads one packed qweight word, gathers its group's zero/scale, and
    // applies W = (code - (raw_zero + 1)) * scale, matching the reference.
    for (int li = tid; li < kBlockK * kBlockN; li += kThreads) {
      const int lk = li / kBlockN;
      const int ln = li % kBlockN;
      const int64_t gk = kb + lk;
      const int64_t gn = bn0 + ln;
      const int32_t word = qw_gmem(gk / 8, gn);
      const int code = (word >> (4 * (gk % 8))) & 0xF;
      const int64_t group = gidx_gmem(gk);
      const int32_t zword = qz_gmem(group, gn / 8);
      const int zero = ((zword >> (4 * (gn % 8))) & 0xF) + 1;
      const float scale = __half2float(sc_gmem(group, gn));
      const float dequant = static_cast<float>(code - zero) * scale;
      w_smem[lk][ln] = __float2half(dequant);
    }
    __syncthreads();

    // Accumulate this CTA's contribution for the owned 4x4 sub-tile. The
    // K-loop is intentionally NOT unrolled: kBlockK=128 full unrolling would
    // explode generated code size and compile memory with no clear win here.
    for (int kk = 0; kk < kBlockK; ++kk) {
      float x_row[kTile];
      float w_col[kTile];
      #pragma unroll
      for (int i = 0; i < kTile; ++i)
        x_row[i] = __half2float(x_smem[tm * kTile + i][kk]);
      #pragma unroll
      for (int j = 0; j < kTile; ++j)
        w_col[j] = __half2float(w_smem[kk][tn * kTile + j]);
      #pragma unroll
      for (int i = 0; i < kTile; ++i)
        #pragma unroll
        for (int j = 0; j < kTile; ++j)
          acc[i][j] += x_row[i] * w_col[j];
    }
    __syncthreads();
  }

  // Write back the FP32 result, masking rows/cols past M/N. The Python and
  // C++ wrappers require N % kBlockN == 0 because the weight-tile load above
  // is intentionally unmasked in V0; M may be partial and is masked here.
  #pragma unroll
  for (int i = 0; i < kTile; ++i)
    #pragma unroll
    for (int j = 0; j < kTile; ++j) {
      const int64_t gm = bm0 + tm * kTile + i;
      const int64_t gn = bn0 + tn * kTile + j;
      if (gm < M && gn < N) out_gmem(gm, gn) = acc[i][j];
    }
}

}  // namespace

// extern "C" launcher so the torch wrapper (a separate, torch-only compile
// unit) can call into this CuTe kernel without including CuTe headers itself.
extern "C" void w4a16_gptq_cutlass_launch(
    const void* __restrict__ x_ptr,
    const int32_t* __restrict__ qweight_ptr,
    const int32_t* __restrict__ qzeros_ptr,
    const void* __restrict__ scales_ptr,
    const int32_t* __restrict__ g_idx_ptr,
    float* __restrict__ out_ptr,
    int64_t M, int64_t N, int64_t K, int64_t G,
    void* stream) {
  dim3 grid(static_cast<unsigned>(cdiv_i64(M, kBlockM)),
            static_cast<unsigned>(cdiv_i64(N, kBlockN)));
  dim3 block(kThreads);
  w4a16_gptq_cutlass_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(x_ptr), qweight_ptr, qzeros_ptr,
      static_cast<const __half*>(scales_ptr), g_idx_ptr, out_ptr, M, N, K, G);
}
