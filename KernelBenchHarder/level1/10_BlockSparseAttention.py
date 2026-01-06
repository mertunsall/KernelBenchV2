import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Block-sparse attention with fixed sparsity pattern.
    Challenge: Efficient computation on sparse blocks while maintaining accuracy.
    Used in BigBird, Longformer, etc.
    """
    def __init__(self, d_model, num_heads, block_size=64):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.block_size = block_size
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, block_mask: torch.Tensor) -> torch.Tensor:
        """
        Block-sparse attention.

        Args:
            Q, K, V: (batch, num_heads, seq_len, d_k)
            block_mask: (num_blocks, num_blocks) binary mask indicating which blocks to compute

        Returns:
            output: (batch, num_heads, seq_len, d_k)
        """
        batch, num_heads, seq_len, d_k = Q.shape
        num_blocks = seq_len // self.block_size

        # Reshape into blocks
        Q_blocks = Q.reshape(batch, num_heads, num_blocks, self.block_size, d_k)
        K_blocks = K.reshape(batch, num_heads, num_blocks, self.block_size, d_k)
        V_blocks = V.reshape(batch, num_heads, num_blocks, self.block_size, d_k)

        # Initialize output
        output = torch.zeros_like(Q_blocks)

        # Compute only non-masked blocks
        for i in range(num_blocks):
            for j in range(num_blocks):
                if block_mask[i, j]:
                    scores = torch.matmul(Q_blocks[:, :, i], K_blocks[:, :, j].transpose(-2, -1)) * self.scale
                    attn = torch.nn.functional.softmax(scores, dim=-1)
                    output[:, :, i] += torch.matmul(attn, V_blocks[:, :, j])

        return output.reshape(batch, num_heads, seq_len, d_k)

batch_size = 4
num_heads = 16
d_model = 1024
seq_len = 4096
block_size = 64

def get_inputs():
    d_k = d_model // num_heads
    Q = torch.rand(batch_size, num_heads, seq_len, d_k)
    K = torch.rand(batch_size, num_heads, seq_len, d_k)
    V = torch.rand(batch_size, num_heads, seq_len, d_k)

    # Create block-diagonal + local pattern
    num_blocks = seq_len // block_size
    block_mask = torch.zeros(num_blocks, num_blocks, dtype=torch.bool)
    for i in range(num_blocks):
        # Diagonal blocks
        block_mask[i, i] = True
        # Adjacent blocks (local attention)
        if i > 0:
            block_mask[i, i-1] = True
        if i < num_blocks - 1:
            block_mask[i, i+1] = True

    return [Q, K, V, block_mask]

def get_init_inputs():
    return [d_model, num_heads, block_size]
