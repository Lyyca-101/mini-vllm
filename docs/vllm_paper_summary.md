# vLLM Paper Summary: Efficient Memory Management for Large Language Model Serving with PagedAttention

## Paper Overview

- **Title**: Efficient Memory Management for Large Language Model Serving with PagedAttention
- **Authors**: Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, Ion Stoica (UC Berkeley)
- **Link**: https://arxiv.org/abs/2309.06180
- **Key Contribution**: PagedAttention - an attention algorithm inspired by OS virtual memory paging

## Background: The Memory Challenge

### KV Cache Problem

During autoregressive generation, LLMs need to store Key-Value cache for all previous tokens:

- **Memory grows linearly** with sequence length
- **Memory is the bottleneck**, not compute
- Traditional systems allocate **contiguous memory** for each sequence
- **Internal fragmentation**: Over-allocation for maximum possible length
- **External fragmentation**: Gaps between allocations

### Existing Approaches and Limitations

| Approach | Limitation |
|----------|------------|
| Continuous allocation | Memory fragmentation, over-provisioning |
| Pre-allocation for max length | Wastes memory for short sequences |
| Static batching | Low GPU utilization |

## PagedAttention: Core Idea

### Inspiration from Operating Systems

PagedAttention borrows concepts from OS virtual memory management:

1. **Paging**: Divide KV cache into fixed-size blocks (pages)
2. **Block tables**: Map logical blocks to physical blocks (like page tables)
3. **On-demand allocation**: Allocate blocks only when needed
4. **Memory sharing**: Copy-on-write for shared prefixes

### Block-level KV Cache Management

```
Logical View (Sequence):    [Block 0] [Block 1] [Block 2] [Block 3]
                                |         |         |         |
                                v         v         v         v
Physical Memory:           [Physical Block 5] [Physical Block 2] [Physical Block 8] [Physical Block 1]
```

**Key insight**: Logical blocks are contiguous from the sequence's perspective, but physical blocks can be scattered anywhere in GPU memory.

### Benefits

1. **Eliminates internal fragmentation**: Only allocate what's needed (at block granularity)
2. **Eliminates external fragmentation**: Physical blocks don't need to be contiguous
3. **Enables memory sharing**: Multiple sequences can share the same physical blocks
4. **Flexible memory management**: Blocks can be allocated/deallocated dynamically

## Key Data Structures

### 1. Block Table

```python
# Logical block -> Physical block mapping
block_table[seq_id][logical_block_idx] = physical_block_idx
```

### 2. Physical Block Metadata

- **Reference count**: For shared blocks (parallel sampling, beam search)
- **Block address**: Pointer to KV cache in GPU memory
- **Block size**: Number of tokens per block (e.g., 16, 32, 64)

## Memory Sharing Scenarios

### 1. Parallel Sampling

When generating multiple outputs from the same prompt:
- Prompt KV cache can be **shared** across all outputs
- Only divergent tokens need separate blocks
- Uses **copy-on-write**: Copy block only when modification is needed

```
Prompt: "Translate to French:"
         |
         v
    [Shared Blocks]
    /    |    \
Output1 Output2 Output3
```

### 2. Beam Search

- Multiple beams share common prefix
- Only differing suffixes need separate memory
- Significant memory savings for wide beams

### 3. Prefix Caching

- Cache KV blocks for common prompts/prefixes
- Reuse across different requests
- Particularly useful for system prompts, few-shot examples

## Scheduling Strategies

### Preemptive Scheduling

When memory is exhausted, vLLM uses preemption:

1. **First-In-First-Out (FIFO)**: Preempt the earliest sequence
2. **Preemption actions**:
   - **Swapping**: Move KV cache to CPU memory
   - **Recomputation**: Discard and recompute when resumed

### Continuous Batching

- Dynamically add new sequences to running batch
- Remove finished sequences immediately
- Better GPU utilization than static batching

### Priority Policy

- **Prefill phase** (processing prompt): Prioritize new requests
- **Decode phase** (generating tokens): Process running sequences

## Comparison: vLLM Paper vs nano-vllm Implementation

### Similarities

| Feature | vLLM Paper | nano-vllm |
|---------|-----------|-----------|
| Block-based KV cache | ✓ | ✓ |
| Block tables | ✓ | ✓ |
| On-demand allocation | ✓ | ✓ |
| Prefix caching | ✓ | ✓ (using xxhash) |
| Preemption | ✓ | ✓ (FIFO) |
| Continuous batching | ✓ | ✓ (via scheduler) |
| Prefill/Decode phases | ✓ | ✓ |

### Implementation Details Comparison

#### Block Manager

**vLLM Paper**:
- Sophisticated block states (FREE, COMPUTED, LAST_ACCESSED)
- Swapping to CPU memory supported
- Block ref counting for shared memory

**nano-vllm (`block_manager.py`)**:
```python
# Simpler implementation
class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.free_blocks: list[int] = list(range(num_blocks))
        self.block_tables: dict[int, list[int]] = {}  # seq_id -> block_table
        self.block_hashes: dict[int, int] = {}  # physical_block -> hash
        self.ref_counts: dict[int, int] = {}  # physical_block -> ref_count
```

#### Scheduler

**vLLM Paper**:
- Supports swapping (to/from CPU)
- Preemption with recomputation option

**nano-vllm (`scheduler.py`)**:
```python
def preempt(self, seq: Sequence):
    # Only recomputation, no swapping
    seq.status = SequenceStatus.WAITING
    self.block_manager.deallocate(seq)
    self.waiting.appendleft(seq)
```

#### Prefix Caching

**vLLM Paper**:
- Block-level caching with hash-based lookup

**nano-vllm (`block_manager.py`)**:
```python
def _get_hash(self, parent_hash: int, token_ids: list[int]) -> int:
    # Uses xxhash for fast hashing
    return xxhash.xxh64(str(parent_hash) + str(token_ids)).intdigest()
```

### Key Differences

| Aspect | vLLM Paper | nano-vllm |
|--------|-----------|-----------|
| **Code size** | ~20K+ lines | ~1,200 lines |
| **Swapping** | Supports CPU swap | No swapping |
| **Distributed** | Supports distributed inference | Single node only |
| **Model support** | Many models | Qwen3 only |
| **API Server** | Full OpenAI-compatible API | Library only |
| **CUDA Graph** | Not mentioned | Uses for decode optimization |
| **Flash Attention** | Custom kernels | Uses flash-attn library |

### Optimizations in nano-vllm Not in Paper

1. **CUDA Graph Capture**:
   - Captures decode kernels at various batch sizes
   - Reduces kernel launch overhead
   - Implemented in `model_runner.py`

2. **torch.compile**:
   - Uses PyTorch's native compilation
   - Applied in `sampler.py`

3. **Flash Attention 2 Integration**:
   - Uses `flash_attn_varlen_func` for prefill
   - Uses `flash_attn_with_kvcache` for decode

## Key Takeaways for Code Reading

### When Reading `block_manager.py`:
1. Look for block allocation/deallocation logic
2. Understand hash computation for prefix caching
3. Trace reference counting for memory sharing

### When Reading `scheduler.py`:
1. Understand prefill vs decode scheduling
2. Trace preemption logic when memory is exhausted
3. See how sequences move between queues (waiting -> running -> finished)

### When Reading `model_runner.py`:
1. Find KV cache allocation
2. Understand CUDA graph capture for decode
3. See how attention metadata is prepared

### When Reading `attention.py`:
1. Find slot_mapping computation (maps tokens to KV cache slots)
2. Understand block_tables usage
3. See Flash Attention integration

## References

- Original paper: https://arxiv.org/abs/2309.06180
- vLLM GitHub: https://github.com/vllm-project/vllm
- nano-vllm GitHub: https://github.com/GereeekExplorer/nano-vllm
