import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused softmax + dropout in a single kernel pass.
    Challenge: Optimize memory bandwidth by avoiding intermediate materialization.
    """
    def __init__(self, dropout_p=0.1):
        super(Model, self).__init__()
        self.dropout_p = dropout_p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fused softmax and dropout.

        Args:
            x: (batch, num_heads, seq_len, seq_len) attention scores

        Returns:
            output: Softmax + dropout applied
        """
        # Numerically stable softmax
        x_max = x.max(dim=-1, keepdim=True)[0]
        x_shifted = x - x_max
        exp_x = torch.exp(x_shifted)
        softmax_out = exp_x / exp_x.sum(dim=-1, keepdim=True)

        # Apply dropout
        if self.training:
            mask = torch.rand_like(softmax_out) > self.dropout_p
            output = softmax_out * mask / (1 - self.dropout_p)
        else:
            output = softmax_out

        return output

batch_size = 32
num_heads = 32
seq_len = 1024

def get_inputs():
    x = torch.randn(batch_size, num_heads, seq_len, seq_len)
    return [x]

def get_init_inputs():
    return [0.1]
