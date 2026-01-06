import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused layer normalization with residual connection and dropout.
    Challenge: Single-kernel fusion of normalization + residual + dropout.
    Common pattern in transformer layers.
    """
    def __init__(self, d_model, dropout=0.1, eps=1e-6):
        super(Model, self).__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.dropout = dropout
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """
        Fused LayerNorm + Residual + Dropout.

        Args:
            x: Input tensor (batch, seq_len, d_model)
            residual: Residual tensor (batch, seq_len, d_model)

        Returns:
            output: LayerNorm(x + dropout(residual))
        """
        # Apply dropout to x
        if self.training and self.dropout > 0:
            x = torch.nn.functional.dropout(x, p=self.dropout)

        # Add residual
        x = x + residual

        # Layer normalization
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        x = self.gamma * x + self.beta

        return x

batch_size = 64
seq_len = 2048
d_model = 4096

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    residual = torch.rand(batch_size, seq_len, d_model)
    return [x, residual]

def get_init_inputs():
    return [d_model, 0.1]
