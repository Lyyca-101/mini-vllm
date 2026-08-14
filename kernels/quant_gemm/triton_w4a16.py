import torch
import triton
import triton.language as tl


@triton.jit
def _w4a16_gptq_kernel(
    x_ptr,
    qweight_ptr,
    qzeros_ptr,
    scales_ptr,
    g_idx_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_qwk: tl.constexpr,
    stride_qwn: tl.constexpr,
    stride_zg: tl.constexpr,
    stride_zn: tl.constexpr,
    stride_sg: tl.constexpr,
    stride_sn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused legacy-GPTQ INT4 unpack, dequantization, and A16 GEMM."""
    block_m = tl.program_id(axis=0)
    block_n = tl.program_id(axis=1)

    offsets_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        offsets_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offsets_k < K

        x = tl.load(
            x_ptr
            + offsets_m[:, None] * stride_xm
            + offsets_k[None, :] * stride_xk,
            mask=(offsets_m[:, None] < M) & k_mask[None, :],
            other=0.0,
        )

        q_words = tl.load(
            qweight_ptr
            + (offsets_k[:, None] // 8) * stride_qwk
            + offsets_n[None, :] * stride_qwn,
            mask=k_mask[:, None] & (offsets_n[None, :] < N),
            other=0,
        )
        q_shifts = (offsets_k % 8) * 4
        q_codes = (q_words >> q_shifts[:, None]) & 0xF

        group_ids = tl.load(
            g_idx_ptr + offsets_k,
            mask=k_mask,
            other=0,
        )
        zero_words = tl.load(
            qzeros_ptr
            + group_ids[:, None] * stride_zg
            + (offsets_n[None, :] // 8) * stride_zn,
            mask=k_mask[:, None] & (offsets_n[None, :] < N),
            other=0,
        )
        zero_shifts = (offsets_n % 8) * 4
        decoded_zeros = (
            (zero_words >> zero_shifts[None, :]) & 0xF
        ) + 1

        scales = tl.load(
            scales_ptr
            + group_ids[:, None] * stride_sg
            + offsets_n[None, :] * stride_sn,
            mask=k_mask[:, None] & (offsets_n[None, :] < N),
            other=0.0,
        )
        weight = (q_codes - decoded_zeros) * scales
        accumulator += tl.dot(x, weight)

    tl.store(
        output_ptr
        + offsets_m[:, None] * stride_om
        + offsets_n[None, :] * stride_on,
        accumulator,
        mask=(offsets_m[:, None] < M) & (offsets_n[None, :] < N),
    )


def w4a16_gptq_triton(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute X[M, K] @ GPTQ(B[K, N]) without materializing B."""
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.dtype != torch.float16:
        raise TypeError(f"x must be float16, got {x.dtype}")
    if qweight.dtype != torch.int32:
        raise TypeError(f"qweight must be int32, got {qweight.dtype}")
    if qzeros.dtype != torch.int32:
        raise TypeError(f"qzeros must be int32, got {qzeros.dtype}")
    if scales.dtype != torch.float16:
        raise TypeError(f"scales must be float16, got {scales.dtype}")
    if g_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"g_idx must be int32 or int64, got {g_idx.dtype}")
    if not (
        x.device
        == qweight.device
        == qzeros.device
        == scales.device
        == g_idx.device
    ):
        raise ValueError("all inputs must be on the same CUDA device")
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D [M, K], got shape {tuple(x.shape)}")
    if qweight.ndim != 2 or qzeros.ndim != 2 or scales.ndim != 2:
        raise ValueError("qweight, qzeros, and scales must be 2-D")
    if g_idx.ndim != 1:
        raise ValueError(f"g_idx must be 1-D, got shape {tuple(g_idx.shape)}")

    M, K = x.shape
    G, N = scales.shape
    if K != g_idx.numel():
        raise ValueError(f"x K={K} must equal g_idx length={g_idx.numel()}")
    if K % 8 != 0 or N % 8 != 0:
        raise ValueError(f"K and N must be divisible by 8, got K={K}, N={N}")
    if qweight.shape != (K // 8, N):
        raise ValueError(
            f"qweight must have shape {(K // 8, N)}, "
            f"got {tuple(qweight.shape)}"
        )
    if qzeros.shape != (G, N // 8):
        raise ValueError(
            f"qzeros must have shape {(G, N // 8)}, "
            f"got {tuple(qzeros.shape)}"
        )

    output = torch.empty((M, N), dtype=torch.float32, device=x.device)
    block_m, block_n, block_k = 16, 64, 32
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    with torch.cuda.device(x.device):
        _w4a16_gptq_kernel[grid](
            x,
            qweight,
            qzeros,
            scales,
            g_idx,
            output,
            M=M,
            N=N,
            K=K,
            stride_xm=x.stride(0),
            stride_xk=x.stride(1),
            stride_qwk=qweight.stride(0),
            stride_qwn=qweight.stride(1),
            stride_zg=qzeros.stride(0),
            stride_zn=qzeros.stride(1),
            stride_sg=scales.stride(0),
            stride_sn=scales.stride(1),
            stride_om=output.stride(0),
            stride_on=output.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return output
