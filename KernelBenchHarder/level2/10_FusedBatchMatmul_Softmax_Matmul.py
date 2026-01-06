import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused batched matmul + softmax + matmul (core attention pattern).
    Challenge: Optimize the QK^T @ softmax @ V pipeline in one kernel.
    """
    def __init__(self, scale_factor=None):
        super(Model, self).__init__()
        self.scale_factor = scale_factor

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Fused attention core: (Q @ K^T) -> softmax -> @ V.

        Args:
            Q: (batch, num_heads, seq_len_q, d_k)
            K: (batch, num_heads, seq_len_k, d_k)
            V: (batch, num_heads, seq_len_k, d_v)

        Returns:
            output: (batch, num_heads, seq_len_q, d_v)
        """
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        if self.scale_factor is not None:
            scores = scores * self.scale_factor

        # Softmax
        attn_weights = torch.nn.functional.softmax(scores, dim=-1)

        # Apply to values
        output = torch.matmul(attn_weights, V)

        return output

batch_size = 32
num_heads = 32
seq_len = 2048
d_k = 64
d_v = 64

def get_inputs():
    Q = torch.rand(batch_size, num_heads, seq_len, d_k)
    K = torch.rand(batch_size, num_heads, seq_len, d_k)
    V = torch.rand(batch_size, num_heads, seq_len, d_v)
    return [Q, K, V]

def get_init_inputs():
    import math
    return [1.0 / math.sqrt(d_k)]
