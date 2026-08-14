import math
import unittest

import torch

from kernels.attention import paged_decode_attention_reference


def make_case(
    context_lens,
    block_size,
    num_q_heads=8,
    num_kv_heads=2,
    head_dim=16,
    seed=20260814,
):
    torch.manual_seed(seed)
    batch = len(context_lens)
    blocks_per_seq = [
        (context_len + block_size - 1) // block_size
        for context_len in context_lens
    ]
    num_blocks = sum(blocks_per_seq) + 3
    max_blocks = max(blocks_per_seq)
    permutation = torch.randperm(num_blocks)

    block_tables = torch.full((batch, max_blocks), -1, dtype=torch.int32)
    offset = 0
    for batch_idx, count in enumerate(blocks_per_seq):
        block_tables[batch_idx, :count] = permutation[offset : offset + count]
        offset += count

    query = torch.randn(
        (batch, num_q_heads, head_dim), dtype=torch.float16
    )
    key_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim),
        dtype=torch.float16,
    )
    value_cache = torch.randn_like(key_cache)
    context_lens_tensor = torch.tensor(context_lens, dtype=torch.int32)
    return query, key_cache, value_cache, block_tables, context_lens_tensor


def dense_oracle(
    query,
    key_cache,
    value_cache,
    block_tables,
    context_lens,
):
    batch, num_q_heads, head_dim = query.shape
    _, block_size, num_kv_heads, _ = key_cache.shape
    group_size = num_q_heads // num_kv_heads
    output = torch.empty_like(query, dtype=torch.float32)

    for batch_idx in range(batch):
        context_len = int(context_lens[batch_idx])
        for query_head in range(num_q_heads):
            kv_head = query_head // group_size
            keys = []
            values = []
            for token_idx in range(context_len):
                logical_block = token_idx // block_size
                block_offset = token_idx % block_size
                physical_block = int(
                    block_tables[batch_idx, logical_block]
                )
                keys.append(
                    key_cache[physical_block, block_offset, kv_head]
                )
                values.append(
                    value_cache[physical_block, block_offset, kv_head]
                )
            key = torch.stack(keys).to(torch.float32)
            value = torch.stack(values).to(torch.float32)
            scores = key @ query[batch_idx, query_head].to(torch.float32)
            probabilities = torch.softmax(
                scores / math.sqrt(head_dim), dim=0
            )
            output[batch_idx, query_head] = probabilities @ value

    return output


class PagedDecodeAttentionReferenceTest(unittest.TestCase):
    def test_random_noncontiguous_block_tables(self):
        inputs = make_case([1, 7, 13], block_size=4)
        expected = dense_oracle(*inputs)
        actual = paged_decode_attention_reference(*inputs)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_context_crosses_block_boundary(self):
        inputs = make_case([15, 16, 17], block_size=16)
        expected = dense_oracle(*inputs)
        actual = paged_decode_attention_reference(*inputs)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_invalid_active_block_is_rejected(self):
        inputs = list(make_case([5], block_size=4))
        inputs[3][0, 1] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            paged_decode_attention_reference(*inputs)


if __name__ == "__main__":
    unittest.main()
