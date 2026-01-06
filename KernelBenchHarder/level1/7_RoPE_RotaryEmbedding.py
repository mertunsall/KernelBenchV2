import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Rotary Position Embedding (RoPE) as used in GPT-NeoX, LLaMA.
    Challenge: Efficient complex number rotation without explicit complex types.
    """
    def __init__(self, d_model, max_seq_len=8192):
        super(Model, self).__init__()
        self.d_model = d_model

        # Precompute rotation frequencies
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)

        self.register_buffer('cos_cached', freqs.cos())
        self.register_buffer('sin_cached', freqs.sin())

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """
        Apply rotary embeddings to input tensor.

        Args:
            x: Input tensor of shape (batch, seq_len, num_heads, d_k)
            position_ids: Position indices of shape (batch, seq_len)

        Returns:
            Rotated tensor of same shape
        """
        seq_len = x.shape[1]
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(2)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(2)

        # Split into even and odd dimensions
        x1 = x[..., ::2]
        x2 = x[..., 1::2]

        # Apply rotation
        rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)

        return rotated.flatten(-2)

batch_size = 16
seq_len = 4096
num_heads = 32
d_k = 128

def get_inputs():
    x = torch.rand(batch_size, seq_len, num_heads, d_k)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    return [x, position_ids]

def get_init_inputs():
    return [d_k, 8192]
