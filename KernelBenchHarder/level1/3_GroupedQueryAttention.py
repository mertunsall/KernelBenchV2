import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Grouped-Query Attention (GQA) as used in modern LLMs like Llama 2.
    Multiple query heads share the same key/value heads.
    Challenge: Efficient memory access with asymmetric head counts.
    """
    def __init__(self, d_model, num_q_heads, num_kv_heads):
        super(Model, self).__init__()
        assert num_q_heads % num_kv_heads == 0
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_q_heads
        self.scale = 1.0 / math.sqrt(self.d_k)
        self.q_per_kv = num_q_heads // num_kv_heads

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Grouped query attention.

        Args:
            Q: (batch, num_q_heads, seq_len, d_k)
            K: (batch, num_kv_heads, seq_len, d_k)
            V: (batch, num_kv_heads, seq_len, d_k)

        Returns:
            output: (batch, num_q_heads, seq_len, d_k)
        """
        batch, _, seq_len, d_k = Q.shape

        # Expand K and V to match Q heads
        K = K.repeat_interleave(self.q_per_kv, dim=1)
        V = V.repeat_interleave(self.q_per_kv, dim=1)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn_weights = torch.nn.functional.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output

batch_size = 8
d_model = 4096
num_q_heads = 32
num_kv_heads = 8
seq_len = 1024

def get_inputs():
    d_k = d_model // num_q_heads
    Q = torch.rand(batch_size, num_q_heads, seq_len, d_k)
    K = torch.rand(batch_size, num_kv_heads, seq_len, d_k)
    V = torch.rand(batch_size, num_kv_heads, seq_len, d_k)
    return [Q, K, V]

def get_init_inputs():
    return [d_model, num_q_heads, num_kv_heads]
