import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Fused causal attention with mask generation on-the-fly.
    Challenge: Generate causal mask within kernel without pre-allocation.
    """
    def __init__(self, d_model, num_heads):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Causal attention with fused masking.

        Args:
            Q, K, V: (batch, num_heads, seq_len, d_k)

        Returns:
            output: (batch, num_heads, seq_len, d_k)
        """
        batch, num_heads, seq_len, d_k = Q.shape

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Apply causal mask (generated on-the-fly)
        # Lower triangular mask
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=scores.device)).bool()
        scores = scores.masked_fill(~causal_mask, float('-inf'))

        # Softmax
        attn = torch.nn.functional.softmax(scores, dim=-1)

        # Apply to values
        output = torch.matmul(attn, V)

        return output

batch_size = 32
num_heads = 32
seq_len = 2048
d_model = 4096

def get_inputs():
    d_k = d_model // num_heads
    Q = torch.rand(batch_size, num_heads, seq_len, d_k)
    K = torch.rand(batch_size, num_heads, seq_len, d_k)
    V = torch.rand(batch_size, num_heads, seq_len, d_k)
    return [Q, K, V]

def get_init_inputs():
    return [d_model, num_heads]
