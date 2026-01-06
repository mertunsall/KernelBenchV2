import torch
import torch.nn as nn

class Model(nn.Module):
    """
    SwiGLU activation (Swish-Gated Linear Unit) as used in PaLM, LLaMA.
    Challenge: Fuse gating mechanism with swish activation efficiently.
    """
    def __init__(self, d_model, d_ff):
        super(Model, self).__init__()
        # GLU variants use 2 projections
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        SwiGLU: swish(W1 @ x) ⊙ (W2 @ x) @ W3

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        swish_output = torch.nn.functional.silu(self.w1(x))  # SiLU is Swish
        gate = self.w2(x)
        return self.w3(swish_output * gate)

batch_size = 32
seq_len = 2048
d_model = 4096
d_ff = 11008  # As in LLaMA

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, d_ff]
