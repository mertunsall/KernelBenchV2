import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Fused cross-attention with KV caching for decoder.
    Challenge: Efficient incremental decoding with cached encoder outputs.
    """
    def __init__(self, d_model, num_heads):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, decoder_input: torch.Tensor, encoder_output: torch.Tensor,
                kv_cache: tuple = None) -> tuple:
        """
        Cross-attention with KV caching.

        Args:
            decoder_input: (batch, 1, d_model) - single token
            encoder_output: (batch, src_len, d_model) - or None if using cache
            kv_cache: Optional cached (K, V)

        Returns:
            output: (batch, 1, d_model)
            new_kv_cache: (K, V) for next step
        """
        batch, _, d_model = decoder_input.shape

        # Query from decoder
        Q = self.q_proj(decoder_input)
        Q = Q.reshape(batch, 1, self.num_heads, self.d_k).transpose(1, 2)

        if kv_cache is None:
            # First step: compute K, V from encoder
            K = self.k_proj(encoder_output)
            V = self.v_proj(encoder_output)
            K = K.reshape(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
            V = V.reshape(batch, -1, self.num_heads, self.d_k).transpose(1, 2)
            kv_cache = (K, V)
        else:
            # Use cached K, V
            K, V = kv_cache

        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)

        # Output projection
        out = out.transpose(1, 2).reshape(batch, 1, d_model)
        out = self.out_proj(out)

        return out, kv_cache

batch_size = 16
src_len = 512
d_model = 2048
num_heads = 16

def get_inputs():
    decoder_input = torch.rand(batch_size, 1, d_model)
    encoder_output = torch.rand(batch_size, src_len, d_model)
    return [decoder_input, encoder_output, None]

def get_init_inputs():
    return [d_model, num_heads]
