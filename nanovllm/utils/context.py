from dataclasses import dataclass

import torch


@dataclass
class AttentionMetadata:
    """Execution metadata derived from scheduled token ranges."""

    slot_mapping: torch.Tensor | None = None
    num_extend_tokens: int = 0
    extend_cu_seqlens_q: torch.Tensor | None = None
    extend_cu_seqlens_k: torch.Tensor | None = None
    max_extend_seqlen_q: int = 0
    max_extend_seqlen_k: int = 0
    extend_block_tables: torch.Tensor | None = None
    single_context_lens: torch.Tensor | None = None
    single_block_tables: torch.Tensor | None = None
    logit_indices: torch.Tensor | None = None

    @property
    def has_extend(self) -> bool:
        return self.num_extend_tokens > 0

    @property
    def has_single(self) -> bool:
        return (
            self.single_context_lens is not None
            and self.single_context_lens.numel() > 0
        )


_CONTEXT = AttentionMetadata()


def get_context() -> AttentionMetadata:
    return _CONTEXT


def set_context(metadata: AttentionMetadata):
    global _CONTEXT
    _CONTEXT = metadata


def reset_context():
    global _CONTEXT
    _CONTEXT = AttentionMetadata()
