import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Flash Decoding for batched LLM inference with variable sequence lengths.
    Challenge: Handle variable-length sequences efficiently without padding overhead.
    """
    def __init__(self, d_model, num_heads):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                seq_lens: torch.Tensor) -> torch.Tensor:
        """
        Batched attention with variable sequence lengths.

        Args:
            Q: (total_q_tokens, num_heads, d_k) - packed queries
            K: (total_kv_tokens, num_heads, d_k) - packed keys
            V: (total_kv_tokens, num_heads, d_k) - packed values
            seq_lens: (batch,) - sequence length for each batch item

        Returns:
            output: (total_q_tokens, num_heads, d_k)
        """
        batch_size = len(seq_lens)

        # Compute cumulative sequence lengths
        cu_seq_lens = torch.cat([torch.tensor([0]), seq_lens.cumsum(0)])

        outputs = []
        for i in range(batch_size):
            start, end = cu_seq_lens[i], cu_seq_lens[i + 1]
            Q_i = Q[start:end]
            K_i = K[start:end]
            V_i = V[start:end]

            scores = torch.matmul(Q_i, K_i.transpose(-2, -1)) * self.scale
            attn = torch.nn.functional.softmax(scores, dim=-1)
            out_i = torch.matmul(attn, V_i)
            outputs.append(out_i)

        return torch.cat(outputs, dim=0)

batch_size = 64
num_heads = 32
d_model = 4096
max_seq_len = 512
min_seq_len = 64

def get_inputs():
    d_k = d_model // num_heads

    # Generate variable sequence lengths
    seq_lens = torch.randint(min_seq_len, max_seq_len, (batch_size,))
    total_tokens = seq_lens.sum().item()

    Q = torch.rand(total_tokens, num_heads, d_k)
    K = torch.rand(total_tokens, num_heads, d_k)
    V = torch.rand(total_tokens, num_heads, d_k)

    return [Q, K, V, seq_lens]

def get_init_inputs():
    return [d_model, num_heads]
