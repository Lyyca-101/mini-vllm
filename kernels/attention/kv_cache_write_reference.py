"""Readable in-place paged K/V cache write reference."""

from __future__ import annotations

import torch


def _validate_inputs(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must be 3-D [T, Hkv, D]")
    if key.shape != value.shape:
        raise ValueError("key and value must have the same shape")
    if key.shape[0] <= 0 or key.shape[1] <= 0 or key.shape[2] <= 0:
        raise ValueError("key and value dimensions must be positive")
    if key.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError("key must use float16, bfloat16, or float32")
    if value.dtype != key.dtype:
        raise TypeError("key and value must have the same dtype")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "key_cache and value_cache must be 4-D "
            "[blocks, block_size, Hkv, D]"
        )
    if key_cache.shape != value_cache.shape:
        raise ValueError("key_cache and value_cache must have the same shape")
    if key_cache.shape[0] <= 0 or key_cache.shape[1] <= 0:
        raise ValueError("cache block dimensions must be positive")
    if key_cache.shape[2:] != key.shape[1:]:
        raise ValueError("cache Hkv and D must match key/value")
    if key_cache.dtype != key.dtype or value_cache.dtype != key.dtype:
        raise TypeError("key, value, and caches must have the same dtype")
    if not key_cache.is_contiguous() or not value_cache.is_contiguous():
        raise ValueError("key_cache and value_cache must be contiguous")
    if slot_mapping.shape != (key.shape[0],):
        raise ValueError("slot_mapping must be 1-D with one entry per token")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise TypeError("slot_mapping must use int32 or int64")
    if not (
        key.device
        == value.device
        == key_cache.device
        == value_cache.device
        == slot_mapping.device
    ):
        raise ValueError("all inputs must be on the same device")
    slots = slot_mapping.to(torch.int64).cpu()
    if torch.any(slots < -1).item():
        raise ValueError("slot_mapping entries must be -1 or non-negative")
    valid_slots = slots[slots >= 0]
    capacity = key_cache.shape[0] * key_cache.shape[1]
    if valid_slots.numel() and torch.any(valid_slots >= capacity).item():
        raise ValueError("slot_mapping entry exceeds cache capacity")
    if valid_slots.unique().numel() != valid_slots.numel():
        raise ValueError("valid slot_mapping entries must be unique")


def _kv_cache_write_reference_unchecked(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = slot_mapping >= 0
    slots = slot_mapping[valid].to(torch.int64)
    flat_key_cache = key_cache.view(-1, *key.shape[1:])
    flat_value_cache = value_cache.view(-1, *value.shape[1:])
    flat_key_cache[slots] = key[valid]
    flat_value_cache[slots] = value[valid]
    return key_cache, value_cache


def kv_cache_write_reference(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write K/V rows in place according to flattened paged-cache slots."""
    _validate_inputs(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
    )
    return _kv_cache_write_reference_unchecked(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
    )


__all__ = ["kv_cache_write_reference"]
