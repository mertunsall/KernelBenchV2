import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Complete GPT-style transformer block with all optimizations.
    Challenge: Optimize entire block end-to-end with fusion opportunities.
    """
    def __init__(self, d_model=4096, num_heads=32, d_ff=16384, dropout=0.1, max_seq_len=8192):
        super(Model, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Pre-LayerNorm architecture
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        # Attention
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # FFN
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

        self.dropout = dropout
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full transformer block forward pass.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        # Attention block
        residual = x
        x = self.ln1(x)

        # Multi-head attention
        batch, seq_len, d_model = x.shape
        qkv = self.qkv_proj(x).reshape(batch, seq_len, 3, self.num_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()
        scores = scores.masked_fill(~causal_mask, float('-inf'))

        attn = torch.nn.functional.softmax(scores, dim=-1)
        if self.training:
            attn = torch.nn.functional.dropout(attn, p=self.dropout)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(batch, seq_len, d_model)
        out = self.out_proj(out)

        if self.training:
            out = torch.nn.functional.dropout(out, p=self.dropout)
        x = residual + out

        # FFN block
        residual = x
        x = self.ln2(x)
        x = self.fc1(x)
        x = torch.nn.functional.gelu(x)
        if self.training:
            x = torch.nn.functional.dropout(x, p=self.dropout)
        x = self.fc2(x)
        if self.training:
            x = torch.nn.functional.dropout(x, p=self.dropout)
        x = residual + x

        return x

batch_size = 16
seq_len = 2048
d_model = 4096
num_heads = 32
d_ff = 16384

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_heads, d_ff, 0.1, 8192]
