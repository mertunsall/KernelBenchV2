import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Mixture of Experts (MoE) Top-K routing with load balancing.
    Challenge: Dynamic routing with irregular workload distribution.
    """
    def __init__(self, d_model, num_experts=8, top_k=2):
        super(Model, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts)

        # Expert networks
        self.experts = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        MoE forward with top-k routing.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        batch, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)

        # Compute routing weights
        gate_logits = self.gate(x_flat)
        routing_weights, selected_experts = torch.topk(gate_logits, self.top_k, dim=-1)
        routing_weights = torch.nn.functional.softmax(routing_weights, dim=-1)

        # Route to experts
        output = torch.zeros_like(x_flat)
        for i in range(self.top_k):
            expert_mask = selected_experts[:, i]
            for expert_id in range(self.num_experts):
                token_mask = expert_mask == expert_id
                if token_mask.any():
                    expert_output = self.experts[expert_id](x_flat[token_mask])
                    output[token_mask] += routing_weights[token_mask, i:i+1] * expert_output

        return output.reshape(batch, seq_len, d_model)

batch_size = 16
seq_len = 1024
d_model = 2048
num_experts = 8
top_k = 2

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_experts, top_k]
