import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    LLaMA-style transformer block: RMSNorm + GQA + SwiGLU + RoPE.
    Challenge: Optimize modern architecture with all advanced components.
    """
    def __init__(self, d_model=4096, num_q_heads=32, num_kv_heads=8, d_ff=11008, max_seq_len=8192):
        super(Model, self).__init__()
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_q_heads

        # RMSNorm
        self.attn_norm = nn.Parameter(torch.ones(d_model))
        self.ffn_norm = nn.Parameter(torch.ones(d_model))
        self.eps = 1e-6

        # GQA projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # SwiGLU FFN
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

        # RoPE
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.d_k, 2).float() / self.d_k))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer('cos_cached', freqs.cos())
        self.register_buffer('sin_cached', freqs.sin())

        self.scale = 1.0 / math.sqrt(self.d_k)

    def apply_rope(self, t, seq_len):
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        t1 = t[..., ::2]
        t2 = t[..., 1::2]
        rotated = torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
        return rotated.flatten(-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        LLaMA transformer block.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        batch, seq_len, d_model = x.shape

        # Attention with RMSNorm
        residual = x
        variance = x.pow(2).mean(-1, keepdim=True)
        x_norm = x * torch.rsqrt(variance + self.eps) * self.attn_norm

        # GQA
        Q = self.q_proj(x_norm).reshape(batch, seq_len, self.num_q_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(x_norm).reshape(batch, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(x_norm).reshape(batch, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)

        # Apply RoPE
        Q = self.apply_rope(Q, seq_len)
        K = self.apply_rope(K, seq_len)

        # Expand K, V for GQA
        K = K.repeat_interleave(self.num_q_heads // self.num_kv_heads, dim=1)
        V = V.repeat_interleave(self.num_q_heads // self.num_kv_heads, dim=1)

        # Causal attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()
        scores = scores.masked_fill(~causal_mask, float('-inf'))
        attn = torch.nn.functional.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)

        out = out.transpose(1, 2).reshape(batch, seq_len, d_model)
        out = self.out_proj(out)
        x = residual + out

        # SwiGLU FFN with RMSNorm
        residual = x
        variance = x.pow(2).mean(-1, keepdim=True)
        x_norm = x * torch.rsqrt(variance + self.eps) * self.ffn_norm

        swish_gate = torch.nn.functional.silu(self.w1(x_norm))
        gate = self.w2(x_norm)
        hidden = swish_gate * gate
        out = self.w3(hidden)
        x = residual + out

        return x

batch_size = 8
seq_len = 2048
d_model = 4096
num_q_heads = 32
num_kv_heads = 8
d_ff = 11008

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_q_heads, num_kv_heads, d_ff, 8192]
