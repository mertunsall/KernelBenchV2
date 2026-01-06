import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused bias addition + GELU + dropout.
    Challenge: Minimize memory transactions for this common FFN pattern.
    """
    def __init__(self, d_ff, dropout=0.1):
        super(Model, self).__init__()
        self.bias = nn.Parameter(torch.zeros(d_ff))
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fused BiasAdd + GELU + Dropout.

        Args:
            x: (batch, seq_len, d_ff)

        Returns:
            output: (batch, seq_len, d_ff)
        """
        # Bias addition
        x = x + self.bias

        # GELU activation
        x = torch.nn.functional.gelu(x)

        # Dropout
        if self.training and self.dropout > 0:
            x = torch.nn.functional.dropout(x, p=self.dropout)

        return x

batch_size = 128
seq_len = 2048
d_ff = 11008

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_ff)
    return [x]

def get_init_inputs():
    return [d_ff, 0.1]
