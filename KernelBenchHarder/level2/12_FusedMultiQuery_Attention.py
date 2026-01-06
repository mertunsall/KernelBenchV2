import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Multi-Query Attention (MQA) with fused operations.
    Challenge: Optimize when K,V have fewer heads than Q (memory-efficient attention).
    Used in PaLM, Falcon models.
    """
    def __init__(self, d_model, num_q_heads, num_kv_heads=1):
        super(Model, self).__init__()
        assert num_q_heads % num_kv_heads == 0
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_q_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Multi-query attention with fusion.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        batch, seq_len, d_model = x.shape

        # Project Q, K, V
        Q = self.q_proj(x).reshape(batch, seq_len, self.num_q_heads, self.d_k).transpose(1, 2)
        K = self.k_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(x).reshape(batch, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)

        # Expand K, V to match Q heads (broadcasting)
        K = K.repeat_interleave(self.num_q_heads // self.num_kv_heads, dim=1)
        V = V.repeat_interleave(self.num_q_heads // self.num_kv_heads, dim=1)

        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)

        # Output
        out = out.transpose(1, 2).reshape(batch, seq_len, d_model)
        out = self.out_proj(out)

        return out

batch_size = 16
seq_len = 2048
d_model = 4096
num_q_heads = 32
num_kv_heads = 1  # Single KV head shared across all Q heads

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_q_heads, num_kv_heads]
