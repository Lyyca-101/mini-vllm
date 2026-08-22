"""Top-level composition for the experimental Qwen3-MoE model path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

from nanovllm.models.qwen3_moe import Qwen3MoeModelIOWeights
from nanovllm.models.qwen3_moe_stack import (
    Qwen3MoeDecoderStack,
    Qwen3MoeLayerObserver,
)
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


class Qwen3MoeFinalNormBackend(Protocol):
    def rms_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class Qwen3MoeModelOutputs:
    embeddings: torch.Tensor
    decoder_output: torch.Tensor
    normalized: torch.Tensor
    logits: torch.Tensor


class Qwen3MoeForCausalLM:
    """Compose model I/O around a separately configured decoder stack."""

    def __init__(
        self,
        spec: Qwen3MoeCheckpointSpec,
        weights: Qwen3MoeModelIOWeights,
        decoder: Qwen3MoeDecoderStack,
        norm_backend: Qwen3MoeFinalNormBackend,
    ) -> None:
        self.spec = spec
        self.weights = weights
        self.decoder = decoder
        self.norm_backend = norm_backend

    def __call__(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        observer: Qwen3MoeLayerObserver | None = None,
    ) -> Qwen3MoeModelOutputs:
        if input_ids.ndim != 1:
            raise ValueError("input_ids must be 1-D [tokens]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use int32 or int64")
        if positions.shape != input_ids.shape:
            raise ValueError("positions must contain one index per token")
        if input_ids.numel() == 0:
            raise ValueError("input_ids must not be empty")
        if (
            input_ids.min().item() < 0
            or input_ids.max().item() >= self.spec.vocab_size
        ):
            raise ValueError("input_ids contain an out-of-range token ID")

        embeddings = F.embedding(input_ids, self.weights.embed_tokens)
        decoder_output = self.decoder(
            embeddings,
            positions,
            cos_sin_cache,
            observer,
        )
        normalized = self.norm_backend.rms_norm(
            decoder_output,
            self.weights.final_norm,
            self.spec.rms_norm_eps,
        )
        logits = F.linear(normalized, self.weights.lm_head).float()
        return Qwen3MoeModelOutputs(
            embeddings=embeddings,
            decoder_output=decoder_output,
            normalized=normalized,
            logits=logits,
        )


__all__ = [
    "Qwen3MoeFinalNormBackend",
    "Qwen3MoeForCausalLM",
    "Qwen3MoeModelOutputs",
]
