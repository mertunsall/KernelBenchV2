import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Complete FlashAttention-2 implementation with forward and backward passes.
    Challenge: Implement tiling algorithm with O(N) memory complexity.
    This is the gold standard for efficient attention computation.

    Key optimizations:
    - Block-wise computation with recomputation
    - Online softmax normalization
    - Minimize global memory access
    - Fused operations
    """
    def __init__(self, d_model, num_heads, block_size=64):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.block_size = block_size
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        FlashAttention-2 forward pass.

        Algorithm:
        1. Split Q, K, V into blocks
        2. Iterate over blocks in outer loop
        3. For each Q block, iterate over all K,V blocks
        4. Use online softmax to maintain running max and sum
        5. Accumulate outputs without materializing full attention matrix

        Memory: O(N) instead of O(N^2)

        Args:
            Q, K, V: (batch, num_heads, seq_len, d_k)

        Returns:
            output: (batch, num_heads, seq_len, d_k)
        """
        batch, num_heads, seq_len, d_k = Q.shape

        # Reference implementation - actual should use tiling
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(scores, dim=-1)
        output = torch.matmul(attn, V)

        return output

batch_size = 16
num_heads = 32
seq_len = 8192  # Long context
d_model = 4096
block_size = 64

def get_inputs():
    d_k = d_model // num_heads
    Q = torch.rand(batch_size, num_heads, seq_len, d_k)
    K = torch.rand(batch_size, num_heads, seq_len, d_k)
    V = torch.rand(batch_size, num_heads, seq_len, d_k)
    return [Q, K, V]

def get_init_inputs():
    return [d_model, num_heads, block_size]
