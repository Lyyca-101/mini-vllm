// Torch binding for Qwen3 FP16 CuTe RMSNorm V0.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void cutlass_rms_norm_launch(
    const void* x_ptr,
    const void* residual_ptr,
    const void* weight_ptr,
    void* output_ptr,
    void* residual_output_ptr,
    int64_t rows,
    int64_t hidden_size,
    float eps,
    bool add_residual,
    void* stream_ptr);

namespace {

void validate_common(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    double eps) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.dim() >= 1, "x must have at least one dimension");
  TORCH_CHECK(x.numel() > 0, "x must be non-empty");
  TORCH_CHECK(weight.dim() == 1, "weight must be 1-D");
  TORCH_CHECK(
      x.scalar_type() == at::kHalf,
      "CuTe RMSNorm V0 requires float16 x");
  TORCH_CHECK(
      weight.scalar_type() == at::kHalf,
      "CuTe RMSNorm V0 requires float16 weight");
  TORCH_CHECK(
      x.device() == weight.device(),
      "x and weight must be on the same CUDA device");
  TORCH_CHECK(
      x.is_contiguous() && weight.is_contiguous(),
      "x and weight must be contiguous");

  const int64_t hidden_size = x.size(-1);
  TORCH_CHECK(
      hidden_size == 128 || hidden_size == 2048,
      "CuTe RMSNorm V0 requires H=128 or H=2048");
  TORCH_CHECK(
      weight.numel() == hidden_size,
      "weight length must equal x.shape[-1]");
  TORCH_CHECK(
      std::isfinite(eps) && eps > 0.0,
      "eps must be finite and positive");
}

}  // namespace

torch::Tensor cutlass_rms_norm_op(
    torch::Tensor x,
    torch::Tensor weight,
    double eps) {
  validate_common(x, weight, eps);
  auto output = torch::empty_like(x);
  const int64_t hidden_size = x.size(-1);
  const int64_t rows = x.numel() / hidden_size;
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_rms_norm_launch(
      x.data_ptr(),
      nullptr,
      weight.data_ptr(),
      output.data_ptr(),
      nullptr,
      rows,
      hidden_size,
      static_cast<float>(eps),
      false,
      stream);
  return output;
}

std::vector<torch::Tensor> cutlass_add_rms_norm_op(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps) {
  validate_common(x, weight, eps);
  TORCH_CHECK(residual.is_cuda(), "residual must be a CUDA tensor");
  TORCH_CHECK(
      residual.sizes() == x.sizes(),
      "residual must have the same shape as x");
  TORCH_CHECK(
      residual.scalar_type() == at::kHalf,
      "CuTe RMSNorm V0 requires float16 residual");
  TORCH_CHECK(
      residual.device() == x.device(),
      "x and residual must be on the same CUDA device");
  TORCH_CHECK(residual.is_contiguous(), "residual must be contiguous");

  auto output = torch::empty_like(x);
  auto residual_output = torch::empty_like(x);
  const int64_t hidden_size = x.size(-1);
  const int64_t rows = x.numel() / hidden_size;
  void* stream = static_cast<void*>(
      c10::cuda::getCurrentCUDAStream().stream());
  cutlass_rms_norm_launch(
      x.data_ptr(),
      residual.data_ptr(),
      weight.data_ptr(),
      output.data_ptr(),
      residual_output.data_ptr(),
      rows,
      hidden_size,
      static_cast<float>(eps),
      true,
      stream);
  return {output, residual_output};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "cutlass_rms_norm",
      &cutlass_rms_norm_op,
      "Qwen3 FP16 RMSNorm via CuTe (CUDA)");
  module.def(
      "cutlass_add_rms_norm",
      &cutlass_add_rms_norm_op,
      "Qwen3 FP16 fused residual-add + RMSNorm via CuTe (CUDA)");
}
