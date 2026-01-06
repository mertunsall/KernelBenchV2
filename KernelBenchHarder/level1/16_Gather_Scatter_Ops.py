import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Gather-scatter operations for embedding lookups with irregular access.
    Challenge: Optimize random memory access patterns common in NLP.
    """
    def __init__(self, vocab_size, embedding_dim):
        super(Model, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, input_ids: torch.Tensor, scatter_indices: torch.Tensor,
                scatter_values: torch.Tensor) -> torch.Tensor:
        """
        Gather embeddings then scatter updates.

        Args:
            input_ids: (batch, seq_len) token indices
            scatter_indices: (num_updates,) indices to update
            scatter_values: (num_updates, embedding_dim) values to scatter

        Returns:
            Updated embeddings of shape (batch, seq_len, embedding_dim)
        """
        # Gather embeddings
        embedded = self.embedding(input_ids)

        # Scatter updates (simplified - actual implementation would update embedding table)
        # This simulates gradient accumulation pattern
        batch, seq_len, emb_dim = embedded.shape
        flat_embedded = embedded.reshape(-1, emb_dim)

        # Update specific positions
        flat_embedded.scatter_add_(0, scatter_indices.unsqueeze(1).expand(-1, emb_dim), scatter_values)

        return flat_embedded.reshape(batch, seq_len, emb_dim)

vocab_size = 50000
embedding_dim = 4096
batch_size = 128
seq_len = 512
num_updates = 10000

def get_inputs():
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    scatter_indices = torch.randint(0, batch_size * seq_len, (num_updates,))
    scatter_values = torch.randn(num_updates, embedding_dim) * 0.01
    return [input_ids, scatter_indices, scatter_values]

def get_init_inputs():
    return [vocab_size, embedding_dim]
