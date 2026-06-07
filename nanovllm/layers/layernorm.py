import torch
from torch import nn


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        # use eps to avoid divide-by-zero when the input is all zeros
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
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
        else:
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
