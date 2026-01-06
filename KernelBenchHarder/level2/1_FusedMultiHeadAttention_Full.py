import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Fully fused multi-head attention: QKV projection + attention + output projection.
    Challenge: Fuse all operations to minimize memory bandwidth.
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fused MHA forward pass.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        batch, seq_len, d_model = x.shape

        # Fused QKV projection
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch, seq_len, 3, self.num_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, num_heads, seq_len, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(scores, dim=-1)

        if self.training and self.dropout > 0:
            attn = torch.nn.functional.dropout(attn, p=self.dropout)

        out = torch.matmul(attn, V)

        # Concatenate heads and project
        out = out.transpose(1, 2).contiguous().reshape(batch, seq_len, d_model)
        out = self.out_proj(out)

        return out

batch_size = 32
seq_len = 2048
d_model = 2048
num_heads = 16

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_heads, 0.1]
