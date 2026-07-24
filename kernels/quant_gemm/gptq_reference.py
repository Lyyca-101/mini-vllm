import torch


def dequantize_gptq_reference(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    """Dequantize a legacy GPTQ INT4 matrix into FP32 [K, N]."""
    if scales.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError(f"scales must be floating point, got {scales.dtype}")

    if g_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"g_idx must be int32 or int64, got {g_idx.dtype}")

    if qweight.dtype != torch.int32:
        raise TypeError(f"qweight must be int32, got {qweight.dtype}")

    if qzeros.dtype != torch.int32:
        raise TypeError(f"qzeros must be int32, got {qzeros.dtype}")

    if not (
        qweight.device == qzeros.device == scales.device == g_idx.device
    ):
        raise ValueError("all inputs must be on the same device")

    if g_idx.ndim != 1:
        raise ValueError(f"g_idx must be 1-D, got shape {tuple(g_idx.shape)}")

    if scales.ndim != 2:
        raise ValueError(f"scales must be 2-D, got shape {tuple(scales.shape)}")

    if qweight.ndim != 2:
        raise ValueError(f"qweight must be 2-D, got shape {tuple(qweight.shape)}")

    if qzeros.ndim != 2:
        raise ValueError(f"qzeros must be 2-D, got shape {tuple(qzeros.shape)}")

    K = g_idx.numel()
    G, N = scales.shape
    K_packed = qweight.shape[0]
    N_packed = qzeros.shape[1]

    if K % 8 != 0:
        raise ValueError(f"K must be divisible by 8, got K={K}")

    if N % 8 != 0:
        raise ValueError(f"N must be divisible by 8, got N={N}")

    if torch.any(g_idx < 0).item():
        raise ValueError("g_idx contains a negative group index")

    if torch.any(g_idx >= G).item():
        raise ValueError(f"g_idx contains a group index >= G={G}")

    if K_packed != K // 8:
        raise ValueError(
            f"qweight.shape[0] must be K/8={K // 8}, got {K_packed}"
        )

    if qweight.shape[1] != N:
        raise ValueError(
            f"qweight.shape[1] must equal N={N}, got {qweight.shape[1]}"
        )

    if qzeros.shape[0] != G:
        raise ValueError(
            f"qzeros.shape[0] must equal G={G}, got {qzeros.shape[0]}"
        )

    if N_packed != N // 8:
        raise ValueError(
            f"qzeros.shape[1] must be N/8={N // 8}, got {N_packed}"
        )

    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)

    q_codes = (qweight[:, None, :] >> shifts[None, :, None]) & 0xF
    q_codes = q_codes.reshape(K, N)

    raw_zeros = (qzeros[:, :, None] >> shifts[None, None, :]) & 0xF
    raw_zeros = raw_zeros.reshape(G, N)
    decoded_zeros = raw_zeros + 1

    group_ids = g_idx.to(torch.long)
    zeros_per_k = decoded_zeros[group_ids]
    scales_per_k = scales[group_ids]

    return (
        q_codes.to(torch.float32) - zeros_per_k.to(torch.float32)
    ) * scales_per_k.to(torch.float32)


def w4a16_linear_reference(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute an FP32 oracle for X[M, K] @ dequant(B[K, N])."""
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"x must be float16 or bfloat16, got {x.dtype}")

    if x.ndim != 2:
        raise ValueError(f"x must be 2-D [M, K], got shape {tuple(x.shape)}")

    if x.device != qweight.device:
        raise ValueError("x and quantized weights must be on the same device")

    K = g_idx.numel()
    if x.shape[1] != K:
        raise ValueError(f"x.shape[1] must equal K={K}, got {x.shape[1]}")

    weight = dequantize_gptq_reference(
        qweight,
        qzeros,
        scales,
        g_idx,
    )
    return x.to(torch.float32) @ weight
