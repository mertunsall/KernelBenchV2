import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Online/streaming softmax computation with numerically stable implementation.
    Challenge: Compute softmax in a single pass without storing intermediate values.
    Uses the online normalization trick for numerical stability.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Numerically stable softmax using online algorithm.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Softmax output of same shape
        """
        # Reference implementation (should be optimized to single-pass)
        x_max = torch.max(x, dim=-1, keepdim=True)[0]
        x_shifted = x - x_max
        exp_x = torch.exp(x_shifted)
        sum_exp = torch.sum(exp_x, dim=-1, keepdim=True)
        return exp_x / sum_exp

batch_size = 128
seq_len = 2048
d_model = 4096

def get_inputs():
    x = torch.randn(batch_size, seq_len, d_model) * 10  # Large range to test stability
    return [x]

def get_init_inputs():
    return []
