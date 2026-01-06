import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fully fused SwiGLU FFN with residual and layer norm.
    Challenge: Fuse gated FFN computation in single kernel.
    """
    def __init__(self, d_model, d_ff, dropout=0.1, eps=1e-6):
        super(Model, self).__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

        # Pre-LN components
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """
        Fused: LayerNorm + SwiGLU FFN + Dropout + Residual.

        Args:
            x: (batch, seq_len, d_model)
            residual: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        # Pre-layer norm
        x_norm = self.norm(x)

        # SwiGLU
        swish_gate = torch.nn.functional.silu(self.w1(x_norm))
        gate = self.w2(x_norm)
        hidden = swish_gate * gate
        output = self.w3(hidden)

        # Dropout + residual
        if self.training and self.dropout > 0:
            output = torch.nn.functional.dropout(output, p=self.dropout)

        return output + residual

batch_size = 32
seq_len = 2048
d_model = 4096
d_ff = 11008

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    residual = torch.rand(batch_size, seq_len, d_model)
    return [x, residual]

def get_init_inputs():
    return [d_model, d_ff, 0.1]
