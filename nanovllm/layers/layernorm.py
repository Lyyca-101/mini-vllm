from collections.abc import Iterable

import torch
from torch import nn


RMS_NORM_BACKENDS = ("torch", "cutlass")
CUTLASS_RMS_NORM_HIDDEN_SIZES = (128, 2048)


def resolve_rms_norm_backend(
    requested: str,
    dtype: torch.dtype,
    hidden_sizes: Iterable[int],
) -> tuple[str, str | None]:
    if requested not in RMS_NORM_BACKENDS:
        raise ValueError(
            f"rms_norm_backend must be one of "
            f"{RMS_NORM_BACKENDS}, got {requested!r}"
        )
    if requested == "torch":
        return requested, None

    unsupported = []
    if dtype != torch.float16:
        unsupported.append(f"dtype={dtype}")
    unsupported_hidden_sizes = sorted(
        {
            hidden_size
            for hidden_size in hidden_sizes
            if hidden_size not in CUTLASS_RMS_NORM_HIDDEN_SIZES
        }
    )
    if unsupported_hidden_sizes:
        unsupported.append(
            f"hidden_sizes={unsupported_hidden_sizes}"
        )
    if unsupported:
        return "torch", ", ".join(unsupported)
    return "cutlass", None


def _cutlass_rms_norm(x, weight, eps, residual=None):
    from kernels.norm.cutlass_rms_norm_loader import (
        _launch_cutlass_add_rms_norm,
        _launch_cutlass_rms_norm,
    )

    x = x.contiguous()
    if residual is None:
        return _launch_cutlass_rms_norm(x, weight, eps)
    residual = residual.contiguous()
    return _launch_cutlass_add_rms_norm(
        x,
        residual,
        weight,
        eps,
    )


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        # use eps to avoid divide-by-zero when the input is all zeros
        self.hidden_size = hidden_size
        self.eps = eps
        self.rms_norm_backend = "torch"
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if self.rms_norm_backend == "cutlass":
            return _cutlass_rms_norm(x, self.weight, self.eps)
        if self.rms_norm_backend != "torch":
            raise RuntimeError(
                f"unknown RMSNorm backend {self.rms_norm_backend!r}"
            )
        return _rms_norm_functional(x,self.weight,self.eps)

    # use torch.compile to ensure
    # add and rms norm are fused into a single kernel
    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        if self.rms_norm_backend == "cutlass":
            return _cutlass_rms_norm(
                x,
                self.weight,
                self.eps,
                residual,
            )
        if self.rms_norm_backend != "torch":
            raise RuntimeError(
                f"unknown RMSNorm backend {self.rms_norm_backend!r}"
            )
        # kernel fusion of add and rms norm, which can
        # save memory and improve performance
        return self.add_rms_forward(x, residual)
        


@torch.compile(dynamic=True)
def _rms_norm_functional(x: torch.Tensor,weight: torch.Tensor,eps: float):
    orig_shape = x.shape
    x_2d = x.flatten(0,-2)

    x_fp32 = x_2d.float()
    # get the mean of the sum of squares of each token's hidden state
    var = x_fp32.pow(2).mean(-1,keepdim=True)
    # get the reciprocal of the root mean square (i.e. RMS) of each token's hidden state
    inv_rms = torch.rsqrt(var + eps)

    # first scale the input tensor by the inverse RMS
    # secondly, scale the normalized tensor by the learnable scaling factor (weight)
    # the reason for doing the second scaling is that the normalized tensor has a mean
    # of 0 and a variance of 1, which may not be optimal for the model's performance.
    # By applying learnable scaling factors, the model can adjust the normalized tensor
    # to better fit the data and improve its performance.
    res = (x_fp32 * inv_rms).to(x.dtype) * weight

    return res.view(orig_shape)


def configure_rms_norm_backend(
    model: nn.Module,
    requested: str,
    dtype: torch.dtype,
) -> tuple[str, str | None]:
    norms = [
        module
        for module in model.modules()
        if isinstance(module, RMSNorm)
    ]
    backend, fallback_reason = resolve_rms_norm_backend(
        requested,
        dtype,
        (module.hidden_size for module in norms),
    )
    for module in norms:
        module.rms_norm_backend = backend
    return backend, fallback_reason
