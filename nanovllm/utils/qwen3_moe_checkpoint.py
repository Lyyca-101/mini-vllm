"""Qwen3-MoE GPTQ checkpoint metadata and layer tensor mapping."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from safetensors import safe_open


@dataclass(frozen=True)
class Qwen3MoeCheckpointSpec:
    hidden_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    num_hidden_layers: int
    max_position_embeddings: int
    rope_theta: float
    rms_norm_eps: float
    norm_topk_prob: bool
    attention_bias: bool
    group_size: int
    bits: int
    desc_act: bool
    torch_dtype: str

    @classmethod
    def from_config(cls, config: Mapping[str, object]):
        quantization = config.get("quantization_config")
        if not isinstance(quantization, Mapping):
            raise ValueError("config is missing quantization_config")
        return cls(
            hidden_size=int(config["hidden_size"]),
            vocab_size=int(config["vocab_size"]),
            num_attention_heads=int(config["num_attention_heads"]),
            num_key_value_heads=int(config["num_key_value_heads"]),
            head_dim=int(config["head_dim"]),
            num_experts=int(config["num_experts"]),
            num_experts_per_tok=int(config["num_experts_per_tok"]),
            moe_intermediate_size=int(config["moe_intermediate_size"]),
            num_hidden_layers=int(config["num_hidden_layers"]),
            max_position_embeddings=int(config["max_position_embeddings"]),
            rope_theta=float(config["rope_theta"]),
            rms_norm_eps=float(config["rms_norm_eps"]),
            norm_topk_prob=bool(config["norm_topk_prob"]),
            attention_bias=bool(config["attention_bias"]),
            group_size=int(quantization["group_size"]),
            bits=int(quantization["bits"]),
            desc_act=bool(quantization["desc_act"]),
            torch_dtype=str(config["torch_dtype"]),
        )

    @classmethod
    def from_json(cls, path: str | Path):
        with Path(path).open() as config_file:
            return cls.from_config(json.load(config_file))

    def validate_supported_layout(self):
        unsupported = []
        if self.bits != 4:
            unsupported.append(f"bits={self.bits}")
        if self.group_size != 128:
            unsupported.append(f"group_size={self.group_size}")
        if self.desc_act:
            unsupported.append("desc_act=true")
        if not self.norm_topk_prob:
            unsupported.append("norm_topk_prob=false")
        if self.attention_bias:
            unsupported.append("attention_bias=true")
        if self.torch_dtype != "float16":
            unsupported.append(f"torch_dtype={self.torch_dtype}")
        if unsupported:
            raise ValueError(
                "unsupported Qwen3-MoE GPTQ layout: "
                + ", ".join(unsupported)
            )


@dataclass(frozen=True)
class TensorMetadata:
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class LayerTensorBinding:
    tensor_name: str
    operator: str
    role: str
    shape: tuple[int, ...]
    dtype: str
    expert_index: int | None = None


@dataclass(frozen=True)
class TensorMismatch:
    tensor_name: str
    expected: TensorMetadata
    actual: TensorMetadata


@dataclass(frozen=True)
class LayerManifestReport:
    layer_index: int
    expected_count: int
    actual_count: int
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    mismatched: tuple[TensorMismatch, ...]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unexpected and not self.mismatched

    def to_dict(self):
        payload = asdict(self)
        payload["ok"] = self.ok
        return payload


def _gptq_projection_bindings(
    *,
    prefix: str,
    operator: str,
    input_size: int,
    output_size: int,
    group_size: int,
    expert_index: int | None = None,
) -> list[LayerTensorBinding]:
    if input_size % 8 or output_size % 8:
        raise ValueError("GPTQ projection sizes must be divisible by 8")
    if input_size % group_size:
        raise ValueError("GPTQ input size must be divisible by group_size")
    groups = input_size // group_size
    fields = (
        ("qweight", (input_size // 8, output_size), "I32"),
        ("qzeros", (groups, output_size // 8), "I32"),
        ("scales", (groups, output_size), "F16"),
        ("g_idx", (input_size,), "I32"),
    )
    return [
        LayerTensorBinding(
            tensor_name=f"{prefix}.{role}",
            operator=operator,
            role=role,
            shape=shape,
            dtype=dtype,
            expert_index=expert_index,
        )
        for role, shape, dtype in fields
    ]


def expected_layer_tensor_bindings(
    spec: Qwen3MoeCheckpointSpec,
    layer_index: int,
) -> tuple[LayerTensorBinding, ...]:
    spec.validate_supported_layout()
    if not 0 <= layer_index < spec.num_hidden_layers:
        raise ValueError(
            f"layer_index must be in [0, {spec.num_hidden_layers}), "
            f"got {layer_index}"
        )

    layer = f"model.layers.{layer_index}"
    hidden = spec.hidden_size
    q_size = spec.num_attention_heads * spec.head_dim
    kv_size = spec.num_key_value_heads * spec.head_dim
    bindings = [
        LayerTensorBinding(
            f"{layer}.input_layernorm.weight",
            "input_rms_norm",
            "weight",
            (hidden,),
            "F16",
        ),
        LayerTensorBinding(
            f"{layer}.post_attention_layernorm.weight",
            "post_attention_rms_norm",
            "weight",
            (hidden,),
            "F16",
        ),
        LayerTensorBinding(
            f"{layer}.self_attn.q_norm.weight",
            "qk_norm_rope",
            "query_norm_weight",
            (spec.head_dim,),
            "F16",
        ),
        LayerTensorBinding(
            f"{layer}.self_attn.k_norm.weight",
            "qk_norm_rope",
            "key_norm_weight",
            (spec.head_dim,),
            "F16",
        ),
        LayerTensorBinding(
            f"{layer}.mlp.gate.weight",
            "moe_router",
            "weight",
            (spec.num_experts, hidden),
            "F16",
        ),
    ]

    for projection, input_size, output_size in (
        ("q_proj", hidden, q_size),
        ("k_proj", hidden, kv_size),
        ("v_proj", hidden, kv_size),
        ("o_proj", q_size, hidden),
    ):
        bindings.extend(
            _gptq_projection_bindings(
                prefix=f"{layer}.self_attn.{projection}",
                operator=f"attention_{projection}",
                input_size=input_size,
                output_size=output_size,
                group_size=spec.group_size,
            )
        )

    for expert_index in range(spec.num_experts):
        expert = f"{layer}.mlp.experts.{expert_index}"
        for projection, input_size, output_size in (
            ("gate_proj", hidden, spec.moe_intermediate_size),
            ("up_proj", hidden, spec.moe_intermediate_size),
            ("down_proj", spec.moe_intermediate_size, hidden),
        ):
            bindings.extend(
                _gptq_projection_bindings(
                    prefix=f"{expert}.{projection}",
                    operator=f"moe_expert_{projection}",
                    input_size=input_size,
                    output_size=output_size,
                    group_size=spec.group_size,
                    expert_index=expert_index,
                )
            )
    return tuple(bindings)


def read_layer_tensor_metadata(
    model_file: str | Path,
    layer_index: int,
) -> dict[str, TensorMetadata]:
    prefix = f"model.layers.{layer_index}."
    metadata = {}
    with safe_open(str(model_file), framework="pt", device="cpu") as tensors:
        for name in tensors.keys():
            if not name.startswith(prefix):
                continue
            tensor_slice = tensors.get_slice(name)
            metadata[name] = TensorMetadata(
                tuple(tensor_slice.get_shape()),
                tensor_slice.get_dtype(),
            )
    return metadata


def validate_layer_tensor_metadata(
    spec: Qwen3MoeCheckpointSpec,
    layer_index: int,
    actual: Mapping[str, TensorMetadata],
) -> LayerManifestReport:
    expected = {
        binding.tensor_name: TensorMetadata(binding.shape, binding.dtype)
        for binding in expected_layer_tensor_bindings(spec, layer_index)
    }
    missing = tuple(sorted(expected.keys() - actual.keys()))
    unexpected = tuple(sorted(actual.keys() - expected.keys()))
    mismatched = tuple(
        TensorMismatch(name, expected[name], actual[name])
        for name in sorted(expected.keys() & actual.keys())
        if expected[name] != actual[name]
    )
    return LayerManifestReport(
        layer_index=layer_index,
        expected_count=len(expected),
        actual_count=len(actual),
        missing=missing,
        unexpected=unexpected,
        mismatched=mismatched,
    )


def operator_tensor_counts(
    bindings: tuple[LayerTensorBinding, ...],
) -> dict[str, int]:
    return dict(sorted(Counter(binding.operator for binding in bindings).items()))


__all__ = [
    "LayerManifestReport",
    "LayerTensorBinding",
    "Qwen3MoeCheckpointSpec",
    "TensorMetadata",
    "expected_layer_tensor_bindings",
    "operator_tensor_counts",
    "read_layer_tensor_metadata",
    "validate_layer_tensor_metadata",
]
