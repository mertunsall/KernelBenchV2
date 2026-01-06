import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Fused RMSNorm + QKV projection + RoPE application.
    Challenge: Multi-stage fusion with complex data dependencies.
    Critical path in LLaMA-style models.
    """
    def __init__(self, d_model, num_heads, max_seq_len=8192, eps=1e-6):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.eps = eps

        # RMSNorm
        self.norm_weight = nn.Parameter(torch.ones(d_model))

        # QKV projection
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)

        # RoPE frequencies
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.d_k, 2).float() / self.d_k))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer('cos_cached', freqs.cos())
        self.register_buffer('sin_cached', freqs.sin())

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Fused RMSNorm + QKV + RoPE.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            Q, K, V with RoPE applied: each (batch, num_heads, seq_len, d_k)
        """
        batch, seq_len, d_model = x.shape

        # RMSNorm
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps) * self.norm_weight

        # QKV projection
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch, seq_len, 3, self.num_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, num_heads, seq_len, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        # Apply RoPE to Q and K
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)

        def apply_rope(t):
            t1 = t[..., ::2]
            t2 = t[..., 1::2]
            rotated = torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
            return rotated.flatten(-2)

        Q = apply_rope(Q)
        K = apply_rope(K)

        return Q, K, V

batch_size = 16
seq_len = 2048
d_model = 4096
num_heads = 32

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_heads, 8192]
