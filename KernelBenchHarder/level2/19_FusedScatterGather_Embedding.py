import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused embedding lookup + positional encoding + dropout.
    Challenge: Optimize irregular memory access with fusion.
    """
    def __init__(self, vocab_size, d_model, max_seq_len=8192, dropout=0.1):
        super(Model, self).__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = dropout

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Fused embedding lookup + positional encoding + dropout.

        Args:
            input_ids: (batch, seq_len) token indices

        Returns:
            output: (batch, seq_len, d_model)
        """
        batch, seq_len = input_ids.shape

        # Token embeddings
        token_embeds = self.token_embedding(input_ids)

        # Position embeddings
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        position_embeds = self.position_embedding(positions)

        # Combine
        embeddings = token_embeds + position_embeds

        # Dropout
        if self.training and self.dropout > 0:
            embeddings = torch.nn.functional.dropout(embeddings, p=self.dropout)

        return embeddings

vocab_size = 50000
d_model = 4096
max_seq_len = 8192
batch_size = 64
seq_len = 2048

def get_inputs():
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    return [input_ids]

def get_init_inputs():
    return [vocab_size, d_model, max_seq_len, 0.1]
