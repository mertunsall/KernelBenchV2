import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Fused backward pass for attention (gradient computation).
    Challenge: Recompute attention scores on-the-fly during backward pass.
    Memory-efficient training as in FlashAttention.
    """
    def __init__(self, d_model, num_heads):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                grad_output: torch.Tensor) -> tuple:
        """
        Attention forward + simulate backward with gradient.

        Args:
            Q, K, V: (batch, num_heads, seq_len, d_k)
            grad_output: Gradient from downstream (batch, num_heads, seq_len, d_k)

        Returns:
            grad_Q, grad_K, grad_V
        """
        # Forward pass
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(scores, dim=-1)
        output = torch.matmul(attn, V)

        # Backward pass (simplified - actual implementation would fuse this)
        # This demonstrates the computation pattern
        grad_V = torch.matmul(attn.transpose(-2, -1), grad_output)
        grad_attn = torch.matmul(grad_output, V.transpose(-2, -1))

        # Softmax backward
        sum_grad = (grad_attn * attn).sum(dim=-1, keepdim=True)
        grad_scores = attn * (grad_attn - sum_grad) * self.scale

        # QK^T backward
        grad_Q = torch.matmul(grad_scores, K)
        grad_K = torch.matmul(grad_scores.transpose(-2, -1), Q)

        return grad_Q, grad_K, grad_V

batch_size = 16
num_heads = 32
seq_len = 1024
d_model = 2048

def get_inputs():
    d_k = d_model // num_heads
    Q = torch.rand(batch_size, num_heads, seq_len, d_k, requires_grad=True)
    K = torch.rand(batch_size, num_heads, seq_len, d_k, requires_grad=True)
    V = torch.rand(batch_size, num_heads, seq_len, d_k, requires_grad=True)
    grad_output = torch.rand(batch_size, num_heads, seq_len, d_k)
    return [Q, K, V, grad_output]

def get_init_inputs():
    return [d_model, num_heads]
