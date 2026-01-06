import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused MoE routing + expert computation + combination.
    Challenge: Optimize irregular control flow and dynamic batching.
    """
    def __init__(self, d_model, d_ff, num_experts=8, top_k=2):
        super(Model, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        self.gate = nn.Linear(d_model, num_experts, bias=False)

        # Expert FFNs
        self.experts_w1 = nn.Parameter(torch.randn(num_experts, d_model, d_ff) * 0.02)
        self.experts_w2 = nn.Parameter(torch.randn(num_experts, d_ff, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fused MoE forward: gate + route + compute + combine.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        batch, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)

        # Routing
        gate_logits = self.gate(x_flat)
        routing_weights, selected_experts = torch.topk(gate_logits, self.top_k, dim=-1)
        routing_weights = torch.nn.functional.softmax(routing_weights, dim=-1)

        # Expert computation
        output = torch.zeros_like(x_flat)

        for k in range(self.top_k):
            for expert_id in range(self.num_experts):
                # Find tokens routed to this expert
                mask = selected_experts[:, k] == expert_id
                if mask.any():
                    expert_input = x_flat[mask]

                    # Expert FFN
                    hidden = torch.nn.functional.gelu(expert_input @ self.experts_w1[expert_id])
                    expert_output = hidden @ self.experts_w2[expert_id]

                    # Weighted combination
                    output[mask] += routing_weights[mask, k:k+1] * expert_output

        return output.reshape(batch, seq_len, d_model)

batch_size = 32
seq_len = 1024
d_model = 2048
d_ff = 8192
num_experts = 8
top_k = 2

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, d_ff, num_experts, top_k]
