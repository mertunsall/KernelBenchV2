import torch
import torch.nn as nn

class Model(nn.Module):
    """
    RMSNorm (Root Mean Square Layer Normalization) as used in T5, LLaMA.
    Simpler than LayerNorm - no mean centering, only RMS normalization.
    Challenge: Optimize single-pass variance computation.
    """
    def __init__(self, d_model, eps=1e-6):
        super(Model, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        RMSNorm normalization.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            Normalized tensor of same shape
        """
        # Compute RMS
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x

batch_size = 64
seq_len = 4096
d_model = 4096

def get_inputs():
    x = torch.randn(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model]
