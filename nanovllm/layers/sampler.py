import torch
from torch import nn


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        scaled_logits = logits.float() / temperatures.unsqueeze(dim=1)
        probs = torch.softmax(scaled_logits, dim=-1)
        exponential = -torch.rand_like(probs).clamp_min(1e-10).log()
        sample_tokens = (probs / exponential).argmax(dim=-1)
        return sample_tokens
