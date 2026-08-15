// CUTLASS SM80 grouped GEMM for one Qwen3-MoE expert projection.
//
// Each expert problem is [M_e, 2048] x [2048, 768]. A metadata kernel builds
// device-side problem sizes, pointers, and leading dimensions directly from
// stable dispatch offsets, avoiding a device-to-host offsets synchronization.

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kNumExperts = 128;
constexpr int kInputSize = 2048;
constexpr int kOutputSize = 768;

using Element = cutlass::half_t;
using ElementAccumulator = float;
using Layout = cutlass::layout::RowMajor;

using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    Element,
    Layout,
    cutlass::ComplexTransform::kNone,
    8,
    Element,
    Layout,
    cutlass::ComplexTransform::kNone,
    8,
    Element,
    Layout,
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
        ElementAccumulator>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    4,
    cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;

using GroupedGemm = cutlass::gemm::device::GemmGrouped<GemmKernel>;

__global__ void grouped_gemm_metadata_kernel(
    const Element* hidden_states,
    const Element* expert_weights,
    const int32_t* expert_offsets,
    Element* output,
    cutlass::gemm::GemmCoord* problem_sizes,
    Element** ptr_a,
    Element** ptr_b,
    Element** ptr_c,
    Element** ptr_d,
    int64_t* lda,
    int64_t* ldb,
    int64_t* ldc,
    int64_t* ldd) {
  const int expert = threadIdx.x;
  if (expert >= kNumExperts) {
    return;
  }

  const int32_t row_begin = expert_offsets[expert];
  const int32_t rows = expert_offsets[expert + 1] - row_begin;
  problem_sizes[expert] =
      cutlass::gemm::GemmCoord(rows, kOutputSize, kInputSize);
  ptr_a[expert] = const_cast<Element*>(
      hidden_states + static_cast<int64_t>(row_begin) * kInputSize);
  ptr_b[expert] = const_cast<Element*>(
      expert_weights + static_cast<int64_t>(expert) * kInputSize *
          kOutputSize);
  ptr_c[expert] = output + static_cast<int64_t>(row_begin) * kOutputSize;
  ptr_d[expert] = output + static_cast<int64_t>(row_begin) * kOutputSize;
  lda[expert] = kInputSize;
  ldb[expert] = kOutputSize;
  ldc[expert] = kOutputSize;
  ldd[expert] = kOutputSize;
}

}  // namespace

extern "C" int cutlass_grouped_gemm_launch(
    const void* hidden_states_ptr,
    const void* expert_weights_ptr,
    const int32_t* expert_offsets_ptr,
    void* output_ptr,
    int32_t* problem_sizes_ptr,
    int64_t* pointer_arrays_ptr,
    int64_t* leading_dims_ptr,
    void* stream_ptr) {
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  auto hidden_states = static_cast<const Element*>(hidden_states_ptr);
  auto expert_weights = static_cast<const Element*>(expert_weights_ptr);
  auto output = static_cast<Element*>(output_ptr);
  auto problem_sizes =
      reinterpret_cast<cutlass::gemm::GemmCoord*>(problem_sizes_ptr);
  auto ptr_a = reinterpret_cast<Element**>(pointer_arrays_ptr);
  auto ptr_b = ptr_a + kNumExperts;
  auto ptr_c = ptr_b + kNumExperts;
  auto ptr_d = ptr_c + kNumExperts;
  auto lda = leading_dims_ptr;
  auto ldb = lda + kNumExperts;
  auto ldc = ldb + kNumExperts;
  auto ldd = ldc + kNumExperts;

  grouped_gemm_metadata_kernel<<<1, kNumExperts, 0, stream>>>(
      hidden_states,
      expert_weights,
      expert_offsets_ptr,
      output,
      problem_sizes,
      ptr_a,
      ptr_b,
      ptr_c,
      ptr_d,
      lda,
      ldb,
      ldc,
      ldd);

  static int threadblock_count = GroupedGemm::sufficient();
  if (threadblock_count <= 0) {
    return static_cast<int>(cutlass::Status::kErrorInternal);
  }

  typename GroupedGemm::EpilogueOutputOp::Params epilogue(1.0f, 0.0f);
  typename GroupedGemm::Arguments arguments(
      problem_sizes,
      kNumExperts,
      threadblock_count,
      epilogue,
      ptr_a,
      ptr_b,
      ptr_c,
      ptr_d,
      lda,
      ldb,
      ldc,
      ldd,
      nullptr);

  GroupedGemm grouped_gemm;
  cutlass::Status status = grouped_gemm.initialize(arguments, nullptr, stream);
  if (status != cutlass::Status::kSuccess) {
    return static_cast<int>(status);
  }
  status = grouped_gemm.run(stream);
  return static_cast<int>(status);
}
