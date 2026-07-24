#!/usr/bin/env python3
"""Inspect Qwen3-MoE GPTQ checkpoint metadata without loading tensor payloads."""

from __future__ import annotations

import argparse
import json
import math
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_MODEL = Path("/opt/models/Qwen3-30B-A3B-GPTQ-Int4")
MODEL_FIELDS = (
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "intermediate_size",
    "vocab_size",
    "torch_dtype",
)
QUANT_FIELDS = (
    "quant_method",
    "checkpoint_format",
    "bits",
    "group_size",
    "sym",
    "desc_act",
    "static_groups",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect config and SafeTensors headers for one Qwen3-MoE GPTQ "
            "decoder layer without loading model weights."
        )
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"Checkpoint directory (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--layer", type=int, default=0, help="Decoder layer to inspect")
    parser.add_argument("--expert", type=int, default=0, help="Expert to expand")
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optional path for the structured inspection result",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            value = json.load(file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"required metadata file not found: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    """Read only the JSON header at the start of a SafeTensors file."""
    file_size = path.stat().st_size
    with path.open("rb") as file:
        length_bytes = file.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"truncated SafeTensors length prefix: {path}")
        header_length = struct.unpack("<Q", length_bytes)[0]
        if header_length <= 0 or header_length > file_size - 8:
            raise ValueError(
                f"invalid SafeTensors header length {header_length} for {path}"
            )
        header_bytes = file.read(header_length)
        if len(header_bytes) != header_length:
            raise ValueError(f"truncated SafeTensors header: {path}")

    header = json.loads(header_bytes)
    if not isinstance(header, dict):
        raise ValueError(f"invalid SafeTensors header object: {path}")
    tensors = {
        name: spec
        for name, spec in header.items()
        if name != "__metadata__" and isinstance(spec, dict)
    }
    return tensors, header_length


def discover_safetensors(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = load_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"missing weight_map object in {index_path}")
        names = sorted(set(weight_map.values()))
        paths = [model_dir / name for name in names]
    else:
        paths = sorted(model_dir.glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no SafeTensors files found in {model_dir}")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing SafeTensors shards: {missing}")
    return paths


def load_tensor_metadata(
    paths: list[Path],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    tensors: dict[str, dict[str, Any]] = {}
    files = []
    for path in paths:
        header, header_bytes = read_safetensors_header(path)
        for name, raw_spec in header.items():
            if name in tensors:
                raise ValueError(f"duplicate tensor metadata: {name}")
            spec = dict(raw_spec)
            spec["file"] = path.name
            offsets = spec.get("data_offsets")
            if isinstance(offsets, list) and len(offsets) == 2:
                spec["storage_bytes"] = offsets[1] - offsets[0]
            tensors[name] = spec
        files.append(
            {
                "name": path.name,
                "file_bytes": path.stat().st_size,
                "header_bytes": header_bytes,
                "tensor_count": len(header),
            }
        )
    return tensors, files


def compact_tensor(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "dtype": spec.get("dtype"),
        "shape": spec.get("shape"),
        "storage_bytes": spec.get("storage_bytes"),
        "file": spec.get("file"),
    }


def storage_bytes(records: list[tuple[str, dict[str, Any]]]) -> int:
    return sum(int(spec.get("storage_bytes", 0)) for _, spec in records)


def expert_schema(
    layer_tensors: dict[str, dict[str, Any]], layer_prefix: str
) -> tuple[list[int], list[dict[str, Any]]]:
    prefix = f"{layer_prefix}.mlp.experts."
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    expert_ids = set()
    for name, spec in layer_tensors.items():
        if not name.startswith(prefix):
            continue
        remainder = name[len(prefix) :]
        expert_text, separator, suffix = remainder.partition(".")
        if not separator or not expert_text.isdigit():
            raise ValueError(f"unexpected expert tensor name: {name}")
        expert_id = int(expert_text)
        expert_ids.add(expert_id)
        grouped[suffix].append((expert_id, spec))

    schema = []
    for suffix, entries in sorted(grouped.items()):
        signatures = sorted(
            {
                (entry.get("dtype"), tuple(entry.get("shape", [])))
                for _, entry in entries
            }
        )
        schema.append(
            {
                "suffix": suffix,
                "count": len(entries),
                "signatures": [
                    {"dtype": dtype, "shape": list(shape)}
                    for dtype, shape in signatures
                ],
            }
        )
    return sorted(expert_ids), schema


def quant_config(model_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    embedded = config.get("quantization_config", {})
    if embedded is None:
        embedded = {}
    if not isinstance(embedded, dict):
        raise ValueError("config.json quantization_config must be an object")
    standalone_path = model_dir / "quantize_config.json"
    standalone = load_json(standalone_path) if standalone_path.exists() else {}
    conflicts = {
        key: {"config.json": embedded[key], "quantize_config.json": standalone[key]}
        for key in embedded.keys() & standalone.keys()
        if embedded[key] != standalone[key]
    }
    merged = dict(embedded)
    merged.update(standalone)
    return {
        "values": {key: merged.get(key) for key in QUANT_FIELDS},
        "conflicts": conflicts,
    }


def expected_gptq_shapes(k: int, n: int, bits: int, group_size: int) -> dict[str, list[int]]:
    if bits <= 0 or 32 % bits != 0:
        raise ValueError(f"bits must divide 32, got {bits}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    pack_factor = 32 // bits
    return {
        "g_idx": [k],
        "qweight": [math.ceil(k / pack_factor), n],
        "qzeros": [math.ceil(k / group_size), math.ceil(n / pack_factor)],
        "scales": [math.ceil(k / group_size), n],
    }


def linear_specs(config: dict[str, Any], layer: int, expert: int) -> list[dict[str, Any]]:
    hidden = int(config["hidden_size"])
    head_dim = int(config["head_dim"])
    q_width = int(config["num_attention_heads"]) * head_dim
    kv_width = int(config["num_key_value_heads"]) * head_dim
    expert_width = int(config["moe_intermediate_size"])
    layer_prefix = f"model.layers.{layer}"
    return [
        {"module": "self_attn.q_proj", "base": f"{layer_prefix}.self_attn.q_proj", "k": hidden, "n": q_width},
        {"module": "self_attn.k_proj", "base": f"{layer_prefix}.self_attn.k_proj", "k": hidden, "n": kv_width},
        {"module": "self_attn.v_proj", "base": f"{layer_prefix}.self_attn.v_proj", "k": hidden, "n": kv_width},
        {"module": "self_attn.o_proj", "base": f"{layer_prefix}.self_attn.o_proj", "k": q_width, "n": hidden},
        {"module": f"mlp.experts.{expert}.gate_proj", "base": f"{layer_prefix}.mlp.experts.{expert}.gate_proj", "k": hidden, "n": expert_width},
        {"module": f"mlp.experts.{expert}.up_proj", "base": f"{layer_prefix}.mlp.experts.{expert}.up_proj", "k": hidden, "n": expert_width},
        {"module": f"mlp.experts.{expert}.down_proj", "base": f"{layer_prefix}.mlp.experts.{expert}.down_proj", "k": expert_width, "n": hidden},
    ]


def validate_linears(
    tensors: dict[str, dict[str, Any]],
    specs: list[dict[str, Any]],
    bits: int,
    group_size: int,
) -> list[dict[str, Any]]:
    results = []
    for item in specs:
        expected = expected_gptq_shapes(item["k"], item["n"], bits, group_size)
        actual = {}
        errors = []
        for suffix, expected_shape in expected.items():
            name = f"{item['base']}.{suffix}"
            tensor = tensors.get(name)
            if tensor is None:
                actual[suffix] = None
                errors.append(f"missing {suffix}")
                continue
            actual_shape = tensor.get("shape")
            actual[suffix] = {
                "dtype": tensor.get("dtype"),
                "shape": actual_shape,
            }
            if actual_shape != expected_shape:
                errors.append(
                    f"{suffix}: expected {expected_shape}, found {actual_shape}"
                )
        results.append(
            {
                "module": item["module"],
                "logical_gemm_b_shape_k_n": [item["k"], item["n"]],
                "pytorch_weight_shape_n_k": [item["n"], item["k"]],
                "expected": expected,
                "actual": actual,
                "status": "ok" if not errors else "error",
                "errors": errors,
            }
        )
    return results


def inspect(model_dir: Path, layer: int, expert: int) -> dict[str, Any]:
    model_dir = model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_dir}")
    config = load_json(model_dir / "config.json")
    num_layers = int(config["num_hidden_layers"])
    num_experts = int(config["num_experts"])
    if not 0 <= layer < num_layers:
        raise ValueError(f"layer must be in [0, {num_layers}), got {layer}")
    if not 0 <= expert < num_experts:
        raise ValueError(f"expert must be in [0, {num_experts}), got {expert}")

    tensor_paths = discover_safetensors(model_dir)
    tensors, files = load_tensor_metadata(tensor_paths)
    layer_prefix = f"model.layers.{layer}"
    layer_items = sorted(
        (name, spec) for name, spec in tensors.items() if name.startswith(f"{layer_prefix}.")
    )
    layer_tensors = dict(layer_items)
    if not layer_tensors:
        raise ValueError(f"no tensors found for {layer_prefix}")

    expert_prefix = f"{layer_prefix}.mlp.experts."
    selected_expert_prefix = f"{expert_prefix}{expert}."
    non_expert_items = [item for item in layer_items if not item[0].startswith(expert_prefix)]
    selected_expert_items = [
        item for item in layer_items if item[0].startswith(selected_expert_prefix)
    ]
    expert_ids, schema = expert_schema(layer_tensors, layer_prefix)
    quant = quant_config(model_dir, config)
    values = quant["values"]
    bits = int(values["bits"])
    group_size = int(values["group_size"])
    linears = validate_linears(
        tensors,
        linear_specs(config, layer, expert),
        bits,
        group_size,
    )
    global_items = sorted(
        (name, spec) for name, spec in tensors.items() if not name.startswith("model.layers.")
    )

    return {
        "model_dir": str(model_dir),
        "model": {key: config.get(key) for key in MODEL_FIELDS},
        "quantization": quant,
        "checkpoint": {
            "files": files,
            "tensor_count": len(tensors),
            "tensor_storage_bytes": storage_bytes(list(tensors.items())),
        },
        "global_tensors": [compact_tensor(name, spec) for name, spec in global_items],
        "layer": {
            "index": layer,
            "tensor_count": len(layer_items),
            "tensor_storage_bytes": storage_bytes(layer_items),
            "non_expert_tensors": [
                compact_tensor(name, spec) for name, spec in non_expert_items
            ],
            "expert_count_found": len(expert_ids),
            "expert_ids_contiguous": expert_ids == list(range(num_experts)),
            "expert_schema": schema,
            "selected_expert": expert,
            "selected_expert_tensors": [
                compact_tensor(name, spec) for name, spec in selected_expert_items
            ],
        },
        "gptq_linears": linears,
    }


def format_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    units = ("B", "KiB", "MiB", "GiB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.2f} {unit}"
        amount /= 1024
    raise AssertionError("unreachable")


def format_tensor(record: dict[str, Any]) -> str:
    return (
        f"{record['name']}: {record['dtype']} {record['shape']} "
        f"({format_bytes(record['storage_bytes'])})"
    )


def print_human(result: dict[str, Any]) -> None:
    model = result["model"]
    quant = result["quantization"]
    checkpoint = result["checkpoint"]
    layer = result["layer"]
    print(f"Model: {result['model_dir']}")
    print("\nArchitecture")
    for key, value in model.items():
        print(f"  {key}: {value}")
    print("\nQuantization")
    for key, value in quant["values"].items():
        print(f"  {key}: {value}")
    print(f"  config_conflicts: {quant['conflicts'] or 'none'}")
    print("\nCheckpoint")
    print(f"  tensors: {checkpoint['tensor_count']}")
    print(f"  tensor storage: {format_bytes(checkpoint['tensor_storage_bytes'])}")
    for file in checkpoint["files"]:
        print(
            f"  {file['name']}: {format_bytes(file['file_bytes'])}, "
            f"header={format_bytes(file['header_bytes'])}, tensors={file['tensor_count']}"
        )
    print("\nGlobal tensors")
    for record in result["global_tensors"]:
        print(f"  {format_tensor(record)}")
    print(f"\nLayer {layer['index']}")
    print(
        f"  tensors={layer['tensor_count']}, "
        f"storage={format_bytes(layer['tensor_storage_bytes'])}, "
        f"experts={layer['expert_count_found']}, "
        f"contiguous_ids={layer['expert_ids_contiguous']}"
    )
    print("  Non-expert tensors")
    for record in layer["non_expert_tensors"]:
        print(f"    {format_tensor(record)}")
    print(f"  Expert {layer['selected_expert']} tensors")
    for record in layer["selected_expert_tensors"]:
        print(f"    {format_tensor(record)}")
    print("  Expert schema")
    for item in layer["expert_schema"]:
        print(
            f"    {item['suffix']}: count={item['count']}, "
            f"signatures={item['signatures']}"
        )
    print("\nGPTQ packed linear validation")
    for item in result["gptq_linears"]:
        print(
            f"  {item['module']}: B[K,N]={item['logical_gemm_b_shape_k_n']}, "
            f"PyTorch W[N,K]={item['pytorch_weight_shape_n_k']}, "
            f"status={item['status']}"
        )
        for name in ("qweight", "qzeros", "scales", "g_idx"):
            actual = item["actual"][name]
            print(
                f"    {name}: expected={item['expected'][name]}, "
                f"actual={None if actual is None else actual['shape']}"
            )
        for error in item["errors"]:
            print(f"    ERROR: {error}")


def main() -> None:
    args = parse_args()
    try:
        result = inspect(args.model, args.layer, args.expert)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    print_human(result)
    if args.json_out is not None:
        json_out = args.json_out.expanduser().resolve()
        json_out.parent.mkdir(parents=True, exist_ok=True)
        with json_out.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2, ensure_ascii=False)
            file.write("\n")
        print(f"\nJSON written to {json_out}")


if __name__ == "__main__":
    main()
