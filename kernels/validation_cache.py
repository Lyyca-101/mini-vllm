"""Identity-keyed memoization for static weight validations.

The kernel loaders re-validate packed weight tensors on every eager call
(canonical g_idx equality, group-range scans). During decode this is free
(CUDA-graph replay skips Python entirely), but an eager prefill forward pays
~20 device-to-host syncs per layer for tensors that never change. This
module runs such validators once per live tensor identity.

Safety: the cache key is (data_ptr, numel, _version) plus a weakref that
must still resolve to the exact same tensor object, so an in-place mutation
(version bump) or an address reuse after free both re-validate.
"""

from __future__ import annotations

import weakref
from typing import Callable

import torch

_validated: dict[tuple, weakref.ref] = {}


def _cache_key(namespace: str, tensor: torch.Tensor) -> tuple:
    try:
        version: int | None = tensor._version
    except RuntimeError:
        # Inference-mode tensors do not track a version counter; the
        # weakref identity check still guards address reuse, and serving
        # weights are not mutated mid-run.
        version = None
    return (namespace, tensor.data_ptr(), tensor.numel(), version)


def run_validation_once(
    tensor: torch.Tensor,
    validate: Callable[[torch.Tensor], None],
    namespace: str,
) -> None:
    """Run validate(tensor) the first time this live tensor is seen.

    ``namespace`` separates independent validators over the same tensor:
    a passing range scan must not satisfy a canonical-layout check (that
    exact cross-talk let a non-canonical g_idx through).
    """
    if torch.cuda.is_current_stream_capturing():
        # Callers skip weight validation during capture; keep the helper
        # safe if invoked anyway.
        return
    key = _cache_key(namespace, tensor)
    reference = _validated.get(key)
    if reference is not None and reference() is tensor:
        return
    validate(tensor)
    _validated[key] = weakref.ref(tensor)


def clear_validation_cache() -> None:
    """Drop all memoized identities (tests that reuse tensors deliberately)."""
    _validated.clear()
