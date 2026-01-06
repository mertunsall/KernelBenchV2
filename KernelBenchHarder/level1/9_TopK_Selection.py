import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Efficient Top-K selection using partial sorting or heap-based approach.
    Challenge: Optimize for large K and avoid full sorting.
    Used in sparse MoE routing, beam search, etc.
    """
    def __init__(self, k):
        super(Model, self).__init__()
        self.k = k

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Select top-k values and indices along the last dimension.

        Args:
            x: Input tensor of shape (batch, n)

        Returns:
            values: Top-k values of shape (batch, k)
            indices: Top-k indices of shape (batch, k)
        """
        return torch.topk(x, self.k, dim=-1)

batch_size = 256
n = 1000000
k = 128

def get_inputs():
    x = torch.rand(batch_size, n)
    return [x]

def get_init_inputs():
    return [k]
