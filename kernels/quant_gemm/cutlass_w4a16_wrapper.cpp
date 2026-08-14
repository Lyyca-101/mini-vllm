// Torch binding for the CuTe W4A16 kernel. This translation unit includes
// only torch/c10 headers (no CuTe), keeping its compile footprint small and
// separate from the CuTe-heavy kernel in cutlass_w4a16.cu. It validates
// inputs and forwards to the extern "C" launcher defined there.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/pybind11.h>
#include <cstdint>

extern "C" void w4a16_gptq_cutlass_launch(
    const void* x_ptr, const int32_t* qweight_ptr, const int32_t* qzeros_ptr,
    const void* scales_ptr, const int32_t* g_idx_ptr, float* out_ptr,
    int64_t M, int64_t N, int64_t K, int64_t G, void* stream);

torch::Tensor w4a16_gptq_cutlass_op(torch::Tensor x, torch::Tensor qweight,
                                    torch::Tensor qzeros, torch::Tensor scales,
                                    torch::Tensor g_idx) {
  // The Python wrapper in cutlass_loader.py raises ValueError/TypeError to
  // match the triton kernel's contract; these TORCH_CHECKs are a second line
  // of defense for direct C++ callers.
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "x must be 2-D [M, K]");
  TORCH_CHECK(x.dtype() == torch::kFloat16, "x must be float16");
  TORCH_CHECK(qweight.dtype() == torch::kInt32, "qweight must be int32");
  TORCH_CHECK(qzeros.dtype() == torch::kInt32, "qzeros must be int32");
  TORCH_CHECK(scales.dtype() == torch::kFloat16, "scales must be float16");
  TORCH_CHECK(g_idx.dtype() == torch::kInt32 || g_idx.dtype() == torch::kInt64,
              "g_idx must be int32 or int64");
  TORCH_CHECK(qweight.dim() == 2 && qzeros.dim() == 2 && scales.dim() == 2,
              "qweight, qzeros, scales must be 2-D");
  TORCH_CHECK(g_idx.dim() == 1, "g_idx must be 1-D");
  TORCH_CHECK(x.device() == qweight.device() && x.device() == qzeros.device() &&
                  x.device() == scales.device() && x.device() == g_idx.device(),
              "all inputs must be on the same CUDA device");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t G = scales.size(0);
  const int64_t N = scales.size(1);
  TORCH_CHECK(K == g_idx.size(0), "x K must equal g_idx length");
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be divisible by 8");
  TORCH_CHECK(qweight.size(0) == K / 8 && qweight.size(1) == N,
              "qweight must have shape [K/8, N]");
  TORCH_CHECK(qzeros.size(0) == G && qzeros.size(1) == N / 8,
              "qzeros must have shape [G, N/8]");
  // V0 loads a full 64-column weight tile in every CTA and has no N-tail
  // mask, so a partial final tile would read beyond the packed tensors.
  TORCH_CHECK(N % 64 == 0,
              "N must be divisible by the kernel BLOCK_N=64");
  TORCH_CHECK(K % 128 == 0, "K must be divisible by the kernel BLOCK_K=128");

  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  w4a16_gptq_cutlass_launch(
      x.data_ptr(), qweight.data_ptr<int32_t>(), qzeros.data_ptr<int32_t>(),
      scales.data_ptr(), g_idx.data_ptr<int32_t>(), out.data_ptr<float>(),
      M, N, K, G, stream);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("w4a16_gptq_cutlass", &w4a16_gptq_cutlass_op,
        "CuTe W4A16 legacy-GPTQ dequant GEMM (CUDA)");
}
