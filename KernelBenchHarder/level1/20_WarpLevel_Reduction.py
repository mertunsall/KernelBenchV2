import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Warp-level reduction primitives for efficient parallel reduction.
    Challenge: Optimize warp-shuffle operations for minimal synchronization.
    """
    def __init__(self, reduction_type='sum'):
        super(Model, self).__init__()
        self.reduction_type = reduction_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform reduction along last dimension using warp-level primitives.

        Args:
            x: (batch, seq_len, d_model) where d_model is multiple of 32

        Returns:
            Reduced tensor of shape (batch, seq_len)
        """
        if self.reduction_type == 'sum':
            return x.sum(dim=-1)
        elif self.reduction_type == 'max':
            return x.max(dim=-1)[0]
        elif self.reduction_type == 'mean':
            return x.mean(dim=-1)
        else:
            raise ValueError(f"Unknown reduction type: {self.reduction_type}")

batch_size = 256
seq_len = 512
d_model = 4096  # Multiple of warp size (32)

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return ['sum']
