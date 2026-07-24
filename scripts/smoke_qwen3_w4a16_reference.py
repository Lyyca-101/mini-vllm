import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernels.quant_gemm import w4a16_linear_reference


def parse_args():
    parser = argparse.ArgumentParser(
        description="CPU smoke test for a real Qwen3 GPTQ INT4 Linear tensor."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Checkpoint directory or a .safetensors file.",
    )
    parser.add_argument(
        "--tensor-prefix",
        default="model.layers.0.self_attn.q_proj",
        help="Linear tensor prefix without qweight/qzeros/scales/g_idx suffix.",
    )
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16"),
        default="float16",
    )
    parser.add_argument("--seed", type=int, default=20260724)
    return parser.parse_args()


def resolve_tensor_file(model: Path, tensor_name: str) -> Path:
    if model.is_file():
        return model

    single_file = model / "model.safetensors"
    if single_file.is_file():
        return single_file

    index_file = model / "model.safetensors.index.json"
    if not index_file.is_file():
        raise FileNotFoundError(
            f"could not find model.safetensors or {index_file}"
        )

    with index_file.open() as file:
        weight_map = json.load(file)["weight_map"]

    try:
        shard_name = weight_map[tensor_name]
    except KeyError as error:
        raise KeyError(f"tensor not found in index: {tensor_name}") from error
    return model / shard_name


def main():
    args = parse_args()
    if args.tokens <= 0:
        raise ValueError(f"--tokens must be positive, got {args.tokens}")

    names = {
        suffix: f"{args.tensor_prefix}.{suffix}"
        for suffix in ("qweight", "qzeros", "scales", "g_idx")
    }
    files = {
        suffix: resolve_tensor_file(args.model, tensor_name)
        for suffix, tensor_name in names.items()
    }
    if len(set(files.values())) != 1:
        raise ValueError("the four GPTQ tensors must be stored in one shard")

    tensor_file = next(iter(files.values()))
    with safe_open(tensor_file, framework="pt", device="cpu") as checkpoint:
        tensors = {
            suffix: checkpoint.get_tensor(tensor_name)
            for suffix, tensor_name in names.items()
        }

    activation_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    K = tensors["g_idx"].numel()
    torch.manual_seed(args.seed)
    x = torch.randn((args.tokens, K), dtype=activation_dtype)
    output = w4a16_linear_reference(
        x,
        tensors["qweight"],
        tensors["qzeros"],
        tensors["scales"],
        tensors["g_idx"],
    )

    result = {
        "tensor_prefix": args.tensor_prefix,
        "tensor_file": str(tensor_file),
        "activation_dtype": str(x.dtype),
        "activation_shape": list(x.shape),
        "output_dtype": str(output.dtype),
        "output_shape": list(output.shape),
        "all_finite": bool(torch.isfinite(output).all().item()),
        "output_min": float(output.min().item()),
        "output_max": float(output.max().item()),
        "output_mean": float(output.mean().item()),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
