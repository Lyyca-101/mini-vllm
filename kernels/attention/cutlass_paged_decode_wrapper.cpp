// Torch binding for the CuTe paged GQA decode attention kernel.

#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <cstdint>

namespace {
constexpr int64_t kSmallPartitionSize = 128;
constexpr int64_t kDefaultPartitionSize = 256;
constexpr int64_t kQueryHeadsPerKv = 8;
constexpr int64_t kMediumContextLimit = 4096;
constexpr int64_t kMediumContextCtaThreshold = 2048;
constexpr int64_t kLongContextCtaThreshold = 512;

static_assert(kSmallPartitionSize % 32 == 0);
static_assert(kDefaultPartitionSize % 32 == 0);
}

extern "C" void paged_decode_attention_cutlass_split_launch(
    const void* query_ptr,
    const void* key_cache_ptr,
    const void* value_cache_ptr,
    const int32_t* block_tables_ptr,
    const int32_t* context_lens_ptr,
    void* partial_output_ptr,
    void* partial_max_ptr,
    void* partial_sum_ptr,
    void* output_ptr,
    int64_t batch,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t num_blocks,
    int64_t block_size,
    int64_t max_blocks,
    int64_t num_partitions,
    int64_t partition_size,
    float softmax_scale,
    void* stream);

extern "C" void paged_decode_attention_cutlass_launch(
    const void* query_ptr,
    const void* key_cache_ptr,
    const void* value_cache_ptr,
    const int32_t* block_tables_ptr,
    const int32_t* context_lens_ptr,
    void* output_ptr,
    int64_t batch,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t num_blocks,
    int64_t block_size,
    int64_t max_blocks,
    float softmax_scale,
    void* stream);

torch::Tensor paged_decode_attention_cutlass_op(
    torch::Tensor query,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor block_tables,
    torch::Tensor context_lens,
    double softmax_scale) {
  TORCH_CHECK(query.is_cuda(), "query must be a CUDA tensor");
  TORCH_CHECK(query.dim() == 3, "query must be 3-D [B, Hq, D]");
  TORCH_CHECK(
      key_cache.dim() == 4 && value_cache.dim() == 4,
      "key_cache and value_cache must be 4-D");
  TORCH_CHECK(
      key_cache.sizes() == value_cache.sizes(),
      "key_cache and value_cache must have the same shape");
  TORCH_CHECK(
      block_tables.dim() == 2,
      "block_tables must be 2-D [B, max_blocks]");
  TORCH_CHECK(context_lens.dim() == 1, "context_lens must be 1-D [B]");
  TORCH_CHECK(query.scalar_type() == at::kHalf, "query must be float16");
  TORCH_CHECK(
      key_cache.scalar_type() == at::kHalf &&
          value_cache.scalar_type() == at::kHalf,
      "key_cache and value_cache must be float16");
  TORCH_CHECK(
      block_tables.scalar_type() == at::kInt,
      "block_tables must be int32");
  TORCH_CHECK(
      context_lens.scalar_type() == at::kInt,
      "context_lens must be int32");
  TORCH_CHECK(
      query.device() == key_cache.device() &&
          query.device() == value_cache.device() &&
          query.device() == block_tables.device() &&
          query.device() == context_lens.device(),
      "all inputs must be on the same CUDA device");
  TORCH_CHECK(
      query.is_contiguous() && key_cache.is_contiguous() &&
          value_cache.is_contiguous() && block_tables.is_contiguous() &&
          context_lens.is_contiguous(),
      "all inputs must be contiguous");

  const int64_t batch = query.size(0);
  const int64_t num_q_heads = query.size(1);
  const int64_t head_dim = query.size(2);
  const int64_t num_blocks = key_cache.size(0);
  const int64_t block_size = key_cache.size(1);
  const int64_t num_kv_heads = key_cache.size(2);
  const int64_t cache_head_dim = key_cache.size(3);
  const int64_t max_blocks = block_tables.size(1);

  TORCH_CHECK(batch > 0, "batch must be positive");
  TORCH_CHECK(
      num_q_heads > 0 && num_kv_heads > 0,
      "query and KV head counts must be positive");
  TORCH_CHECK(
      num_blocks > 0 && block_size > 0 && max_blocks > 0,
      "cache and block table must be non-empty");
  TORCH_CHECK(head_dim == 128, "CuTe kernel requires head_dim=128");
  TORCH_CHECK(
      std::isfinite(softmax_scale) && softmax_scale > 0.0,
      "softmax_scale must be finite and positive");
  TORCH_CHECK(
      cache_head_dim == head_dim,
      "cache head_dim must equal query head_dim");
  TORCH_CHECK(
      num_q_heads % num_kv_heads == 0,
      "num_q_heads must be divisible by num_kv_heads");
  TORCH_CHECK(
      block_tables.size(0) == batch,
      "block_tables batch dimension must match query");
  TORCH_CHECK(
      context_lens.numel() == batch,
      "context_lens length must match query batch");

  auto output = torch::empty(query.sizes(), query.options());
  void* stream = static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
  const int64_t max_context = max_blocks * block_size;
  if (max_context <= kDefaultPartitionSize) {
    paged_decode_attention_cutlass_launch(
        query.data_ptr(),
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        block_tables.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        output.data_ptr(),
        batch,
        num_q_heads,
        num_kv_heads,
        num_blocks,
        block_size,
        max_blocks,
        static_cast<float>(softmax_scale),
        stream);
  } else {
    const int64_t default_num_partitions =
        (max_context + kDefaultPartitionSize - 1) /
        kDefaultPartitionSize;
    const int64_t adaptive_cta_threshold =
        max_context <= kMediumContextLimit
            ? kMediumContextCtaThreshold
            : kLongContextCtaThreshold;
    // P128 improves low-CTA Qwen3 GQA workloads by exposing more partition
    // parallelism. Keep P256 once the measured A800 workload is sufficiently
    // wide, and retain the conservative P256 path for other GQA ratios.
    const bool use_small_partition =
        num_q_heads == num_kv_heads * kQueryHeadsPerKv &&
        batch * num_kv_heads * default_num_partitions <
            adaptive_cta_threshold;
    const int64_t partition_size = use_small_partition
        ? kSmallPartitionSize
        : kDefaultPartitionSize;
    const int64_t num_partitions =
        (max_context + partition_size - 1) / partition_size;

    auto float_options = query.options().dtype(at::kFloat);
    auto partial_output = torch::empty(
        {batch, num_q_heads, num_partitions, head_dim},
        float_options);
    auto partial_max = torch::empty(
        {batch, num_q_heads, num_partitions},
        float_options);
    auto partial_sum = torch::empty(
        {batch, num_q_heads, num_partitions},
        float_options);
    paged_decode_attention_cutlass_split_launch(
        query.data_ptr(),
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        block_tables.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        partial_output.data_ptr(),
        partial_max.data_ptr(),
        partial_sum.data_ptr(),
        output.data_ptr(),
        batch,
        num_q_heads,
        num_kv_heads,
        num_blocks,
        block_size,
        max_blocks,
        num_partitions,
        partition_size,
        static_cast<float>(softmax_scale),
        stream);
  }
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "paged_decode_attention_cutlass",
      &paged_decode_attention_cutlass_op,
      "CuTe paged GQA decode attention (CUDA)");
}
