import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    ALiBi (Attention with Linear Biases) position encoding.
    Challenge: Efficiently apply position-dependent bias without explicit embeddings.
    Used in BLOOM, MPT models.
    """
    def __init__(self, num_heads):
        super(Model, self).__init__()
        self.num_heads = num_heads

        # Compute slopes for each head
        def get_slopes(n):
            def get_slopes_power_of_2(n):
                start = 2 ** (-(2 ** -(math.log2(n) - 3)))
                ratio = start
                return [start * ratio ** i for i in range(n)]

            if math.log2(n).is_integer():
                return get_slopes_power_of_2(n)
            else:
                closest_power_of_2 = 2 ** math.floor(math.log2(n))
                return get_slopes_power_of_2(closest_power_of_2) + \
                       get_slopes(2 * closest_power_of_2)[0::2][:n - closest_power_of_2]

        slopes = torch.tensor(get_slopes(num_heads))
        self.register_buffer('slopes', slopes)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        Attention with ALiBi position bias.

        Args:
            Q, K, V: (batch, num_heads, seq_len, d_k)

        Returns:
            output: (batch, num_heads, seq_len, d_k)
        """
        batch, num_heads, seq_len, d_k = Q.shape

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # Add ALiBi bias
        position_bias = torch.arange(seq_len, device=Q.device).unsqueeze(0) - \
                        torch.arange(seq_len, device=Q.device).unsqueeze(1)
        position_bias = position_bias.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
        alibi_bias = position_bias * self.slopes.view(1, -1, 1, 1)

        scores = scores + alibi_bias

        attn = torch.nn.functional.softmax(scores, dim=-1)
        output = torch.matmul(attn, V)

        return output

batch_size = 8
num_heads = 16
seq_len = 2048
d_k = 64

def get_inputs():
    Q = torch.rand(batch_size, num_heads, seq_len, d_k)
    K = torch.rand(batch_size, num_heads, seq_len, d_k)
    V = torch.rand(batch_size, num_heads, seq_len, d_k)
    return [Q, K, V]

def get_init_inputs():
    return [num_heads]
