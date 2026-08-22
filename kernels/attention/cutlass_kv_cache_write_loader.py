"""JIT loader for Qwen3 FP16 paged K/V cache write CuTe V0."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_DEFAULT_CUTLASS_HOME = "/root/CUTLASS"
_DEFAULT_TORCH_CUDA_ARCH_LIST = "8.0"
_DEFAULT_OPT = "3"

_module = None


def _resolve_cutlass_include() -> str:
    home = os.environ.get("CUTLASS_HOME", _DEFAULT_CUTLASS_HOME)
    include = Path(home) / "include"
    if not include.is_dir():
        raise RuntimeError(
            f"CUTLASS include directory not found at {include}. "
            "Set CUTLASS_HOME to a CUTLASS source tree."
        )
    return str(include)


def _extension_name() -> str:
    torch_tag = "".join(
        character if character.isalnum() else "_"
        for character in torch.__version__
    )
    return f"cutlass_kv_cache_write_v0_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_KV_CACHE_WRITE_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_kv_cache_write.cu"),
                str(src_dir / "cutlass_kv_cache_write_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _validate_inputs(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    if not key.is_cuda or not value.is_cuda:
        raise ValueError("key and value must be CUDA tensors")
    if key.ndim != 3 or key.shape[1:] != (4, 128):
        raise ValueError("key must have shape [T, 4, 128]")
    if value.shape != key.shape:
        raise ValueError("value must have the same [T, 4, 128] shape as key")
    if key.shape[0] <= 0:
        raise ValueError("key and value must have at least one token")
    if key.dtype != torch.float16 or value.dtype != torch.float16:
        raise TypeError("CuTe KV cache write V0 requires float16 K/V")
    if key.device != value.device:
        raise ValueError("key and value must be on the same CUDA device")
    for tensor, name in ((key, "key"), (value, "value")):
        if tensor.stride()[-2:] != (128, 1):
            raise ValueError(f"{name} must be contiguous within each head")
        if tensor.stride(0) < 512:
            raise ValueError(f"{name} token stride must not overlap rows")
        if tensor.stride(0) % 8 != 0 or tensor.data_ptr() % 16 != 0:
            raise ValueError(f"{name} must preserve 16-byte alignment")
    if key_cache.ndim != 4 or key_cache.shape[2:] != (4, 128):
        raise ValueError(
            "key_cache must have shape [blocks, block_size, 4, 128]"
        )
    if key_cache.shape != value_cache.shape:
        raise ValueError("value_cache must have the same shape as key_cache")
    if key_cache.shape[0] <= 0 or key_cache.shape[1] <= 0:
        raise ValueError("cache block dimensions must be positive")
    for cache, name in (
        (key_cache, "key_cache"),
        (value_cache, "value_cache"),
    ):
        if not cache.is_cuda or cache.device != key.device:
            raise ValueError(f"{name} must be on the key CUDA device")
        if cache.dtype != torch.float16:
            raise TypeError(f"{name} must use float16")
        if not cache.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if cache.data_ptr() % 16 != 0:
            raise ValueError(f"{name} must be 16-byte aligned")
    if slot_mapping.shape != (key.shape[0],):
        raise ValueError("slot_mapping must be 1-D with one entry per token")
    if slot_mapping.dtype != torch.int32:
        raise TypeError("slot_mapping must use int32")
    if not slot_mapping.is_cuda or slot_mapping.device != key.device:
        raise ValueError("slot_mapping must be on the key CUDA device")
    if not slot_mapping.is_contiguous():
        raise ValueError("slot_mapping must be contiguous")
    slots = slot_mapping.cpu()
    if torch.any(slots < -1).item():
        raise ValueError("slot_mapping entries must be -1 or non-negative")
    valid_slots = slots[slots >= 0]
    capacity = key_cache.shape[0] * key_cache.shape[1]
    if valid_slots.numel() and torch.any(valid_slots >= capacity).item():
        raise ValueError("slot_mapping entry exceeds cache capacity")
    if valid_slots.unique().numel() != valid_slots.numel():
        raise ValueError("valid slot_mapping entries must be unique")


def _launch_cutlass_kv_cache_write(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.cuda.device(key.device):
        actual_key_cache, actual_value_cache = (
            _get_module().cutlass_kv_cache_write(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
            )
        )
    return actual_key_cache, actual_value_cache


def cutlass_kv_cache_write(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write Qwen3 K/V rows in place via the CuTe CUDA V0 kernel."""
    _validate_inputs(key, value, key_cache, value_cache, slot_mapping)
    return _launch_cutlass_kv_cache_write(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
    )


__all__ = ["cutlass_kv_cache_write"]
