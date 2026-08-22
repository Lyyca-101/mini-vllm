"""Streaming composition for experimental Qwen3-MoE decoder layers."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from nanovllm.models.qwen3_moe_layer import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeLayerStageOutputs,
)
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


Qwen3MoeLayerFactory = Callable[[int], Qwen3MoeDecoderLayer]
Qwen3MoeLayerObserver = Callable[
    [int, torch.Tensor, Qwen3MoeLayerStageOutputs],
    None,
]


class Qwen3MoeDecoderStack:
    """Run an ordered layer range without owning all layer weights.

    ``layer_factory`` is called immediately before each layer executes. This
    keeps checkpoint I/O and backend selection outside the composition logic,
    and allows a caller to load one layer at a time for bounded GPU memory.
    An optional observer can copy stage tensors or collect summaries without
    making capture a requirement of the execution path.
    """

    def __init__(
        self,
        spec: Qwen3MoeCheckpointSpec,
        layer_indices: Sequence[int],
        layer_factory: Qwen3MoeLayerFactory,
    ) -> None:
        indices = tuple(int(index) for index in layer_indices)
        if not indices:
            raise ValueError("layer_indices must not be empty")
        if any(
            index < 0 or index >= spec.num_hidden_layers
            for index in indices
        ):
            raise ValueError(
                "layer indices must be in "
                f"[0, {spec.num_hidden_layers})"
            )
        if any(right <= left for left, right in zip(indices, indices[1:])):
            raise ValueError("layer_indices must be strictly increasing")

        self.spec = spec
        self.layer_indices = indices
        self.layer_factory = layer_factory

    def __call__(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        observer: Qwen3MoeLayerObserver | None = None,
    ) -> torch.Tensor:
        if hidden_states.ndim != 2:
            raise ValueError("hidden_states must be 2-D [tokens, hidden]")
        if hidden_states.shape[1] != self.spec.hidden_size:
            raise ValueError(
                f"hidden size must be {self.spec.hidden_size}, "
                f"got {hidden_states.shape[1]}"
            )
        if positions.shape != (hidden_states.shape[0],):
            raise ValueError("positions must contain one index per token")

        current = hidden_states
        for layer_index in self.layer_indices:
            layer = self.layer_factory(layer_index)
            outputs = layer(current, positions, cos_sin_cache)
            if observer is not None:
                observer(layer_index, current, outputs)
            current = outputs.block_output
            del outputs, layer
        return current


__all__ = [
    "Qwen3MoeDecoderStack",
    "Qwen3MoeLayerFactory",
    "Qwen3MoeLayerObserver",
]
