import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass
class Config:
    # The path to the model directory
    # which should contain the model files and the config.json file
    # and tokenizer files if using the tokenizer for preprocessing
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    # enforce_eager is used to enforce eager execution for the model
    # which can be useful for debugging and profiling
    enforce_eager: bool = False
    decode_attention_backend: str = "flash"
    kv_cache_write_backend: str = "triton"
    rms_norm_backend: str = "torch"
    qk_norm_rope_backend: str = "torch"
    # None defers to the per-family default resolved by the model registry:
    # "auto" for Qwen3-MoE, "cutlass" for every other model family.
    quant_gemm_backend: str | None = None
    execution_policy: str = "single_forward"
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.decode_attention_backend not in ("flash", "cutlass"):
            raise ValueError(
                "decode_attention_backend must be \"flash\" or \"cutlass\""
            )
        if self.kv_cache_write_backend not in ("triton", "cutlass"):
            raise ValueError(
                "kv_cache_write_backend must be \"triton\" or \"cutlass\""
            )
        if self.rms_norm_backend not in ("torch", "cutlass"):
            raise ValueError(
                "rms_norm_backend must be \"torch\" or \"cutlass\""
            )
        if self.qk_norm_rope_backend not in ("torch", "cutlass"):
            raise ValueError(
                "qk_norm_rope_backend must be \"torch\" or \"cutlass\""
            )
        if self.quant_gemm_backend not in (
            "triton",
            "cutlass",
            "grouped",
            "auto",
            None,
        ):
            raise ValueError(
                "quant_gemm_backend must be \"triton\", \"cutlass\", "
                "\"grouped\", \"auto\", or None (per-family default)"
            )
        if self.execution_policy not in (
            "single_forward",
            "split_graph_eager",
        ):
            raise ValueError(
                "execution_policy must be \"single_forward\" or "
                "\"split_graph_eager\""
            )
        if (
            self.decode_attention_backend == "cutlass"
            and not self.enforce_eager
        ):
            raise ValueError(
                "CUTLASS decode attention currently requires "
                "enforce_eager=True"
            )
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
