import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    FlashAttention-2 style attention with tiling and recomputation.
    This requires implementing attention with O(1) memory complexity
    by recomputing attention scores in tiles during the backward pass.
    """
    def __init__(self, d_model, num_heads):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Efficient attention computation using tiling strategy.

        Args:
            Q, K, V: (batch, num_heads, seq_len, d_k)

        Returns:
            output: (batch, num_heads, seq_len, d_k)
        """
        # Standard attention for reference
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_weights = torch.nn.functional.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output

batch_size = 16
num_heads = 32
seq_len = 2048
d_model = 2048

def get_inputs():
    d_k = d_model // num_heads
    Q = torch.rand(batch_size, num_heads, seq_len, d_k)
    K = torch.rand(batch_size, num_heads, seq_len, d_k)
    V = torch.rand(batch_size, num_heads, seq_len, d_k)
    return [Q, K, V]

def get_init_inputs():
    return [d_model, num_heads]
