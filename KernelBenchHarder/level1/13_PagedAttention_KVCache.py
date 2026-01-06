import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Paged Attention with KV-cache as used in vLLM.
    Challenge: Non-contiguous memory access for paged KV cache blocks.
    """
    def __init__(self, d_model, num_heads, block_size=16):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.block_size = block_size
        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, Q: torch.Tensor, K_cache: torch.Tensor, V_cache: torch.Tensor,
                block_tables: torch.Tensor, context_lens: torch.Tensor) -> torch.Tensor:
        """
        Paged attention with block-based KV cache.

        Args:
            Q: Query (batch, num_heads, 1, d_k) - single token generation
            K_cache: Paged K cache (num_blocks, block_size, num_heads, d_k)
            V_cache: Paged V cache (num_blocks, block_size, num_heads, d_k)
            block_tables: Mapping from sequence to blocks (batch, max_blocks)
            context_lens: Actual context length for each sequence (batch,)

        Returns:
            output: (batch, num_heads, 1, d_k)
        """
        batch_size = Q.shape[0]
        output = []

        for i in range(batch_size):
            # Get blocks for this sequence
            num_blocks = (context_lens[i] + self.block_size - 1) // self.block_size
            blocks = block_tables[i, :num_blocks]

            # Gather K and V from paged blocks
            K_seq = K_cache[blocks].reshape(-1, self.num_heads, self.d_k)[:context_lens[i]]
            V_seq = V_cache[blocks].reshape(-1, self.num_heads, self.d_k)[:context_lens[i]]

            # Standard attention for this sequence
            scores = torch.matmul(Q[i], K_seq.transpose(-2, -1)) * self.scale
            attn = torch.nn.functional.softmax(scores, dim=-1)
            out = torch.matmul(attn, V_seq)
            output.append(out)

        return torch.stack(output)

batch_size = 32
num_heads = 32
d_model = 4096
max_seq_len = 2048
block_size = 16
num_blocks = 4096

def get_inputs():
    d_k = d_model // num_heads
    Q = torch.rand(batch_size, num_heads, 1, d_k)
    K_cache = torch.rand(num_blocks, block_size, num_heads, d_k)
    V_cache = torch.rand(num_blocks, block_size, num_heads, d_k)

    # Random block tables
    max_blocks_per_seq = max_seq_len // block_size
    block_tables = torch.randint(0, num_blocks, (batch_size, max_blocks_per_seq))

    # Random context lengths
    context_lens = torch.randint(block_size, max_seq_len, (batch_size,))

    return [Q, K_cache, V_cache, block_tables, context_lens]

def get_init_inputs():
    return [d_model, num_heads, block_size]
