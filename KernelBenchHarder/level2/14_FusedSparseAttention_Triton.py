import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Sparse attention with fused computation only on non-zero blocks.
    Challenge: Optimize sparse computation with block-wise fusion.
    """
    def __init__(self, d_model, num_heads, block_size=64, sparsity_pattern='strided'):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.block_size = block_size
        self.scale = 1.0 / math.sqrt(self.d_k)
        self.sparsity_pattern = sparsity_pattern

    def create_sparsity_mask(self, seq_len):
        """Create block-sparse attention mask."""
        num_blocks = seq_len // self.block_size
        mask = torch.zeros(num_blocks, num_blocks, dtype=torch.bool)

        if self.sparsity_pattern == 'strided':
            # Strided pattern: attend to every k-th block
            stride = 4
            for i in range(num_blocks):
                for j in range(0, num_blocks, stride):
                    mask[i, j] = True
                # Always attend to local blocks
                if i > 0:
                    mask[i, i-1] = True
                mask[i, i] = True
                if i < num_blocks - 1:
                    mask[i, i+1] = True

        return mask

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Sparse attention with block fusion.

        Args:
            Q, K, V: (batch, num_heads, seq_len, d_k)

        Returns:
            output: (batch, num_heads, seq_len, d_k)
        """
        batch, num_heads, seq_len, d_k = Q.shape
        num_blocks = seq_len // self.block_size

        # Create sparsity mask
        block_mask = self.create_sparsity_mask(seq_len)

        # Reshape into blocks
        Q_blocks = Q.reshape(batch, num_heads, num_blocks, self.block_size, d_k)
        K_blocks = K.reshape(batch, num_heads, num_blocks, self.block_size, d_k)
        V_blocks = V.reshape(batch, num_heads, num_blocks, self.block_size, d_k)

        output = torch.zeros_like(Q_blocks)

        # Compute only non-masked blocks
        for i in range(num_blocks):
            attn_sum = None
            block_output = torch.zeros_like(Q_blocks[:, :, i])

            for j in range(num_blocks):
                if block_mask[i, j]:
                    scores = torch.matmul(Q_blocks[:, :, i], K_blocks[:, :, j].transpose(-2, -1)) * self.scale
                    exp_scores = torch.exp(scores - scores.max(dim=-1, keepdim=True)[0])

                    if attn_sum is None:
                        attn_sum = exp_scores.sum(dim=-1, keepdim=True)
                    else:
                        attn_sum = attn_sum + exp_scores.sum(dim=-1, keepdim=True)

                    block_output += torch.matmul(exp_scores, V_blocks[:, :, j])

            output[:, :, i] = block_output / attn_sum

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
    return [Q, K, V]

def get_init_inputs():
    return [d_model, num_heads, block_size, 'strided']
