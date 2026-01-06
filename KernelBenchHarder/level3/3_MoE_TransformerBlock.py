import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Mixture of Experts transformer block with top-k routing.
    Challenge: Optimize irregular compute with dynamic expert selection.
    """
    def __init__(self, d_model=2048, num_heads=16, d_ff=8192, num_experts=8, top_k=2):
        super(Model, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.num_experts = num_experts
        self.top_k = top_k

        # Attention components
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # MoE components
        self.ln2 = nn.LayerNorm(d_model)
        self.gate = nn.Linear(d_model, num_experts, bias=False)

        # Expert networks
        self.experts_w1 = nn.Parameter(torch.randn(num_experts, d_model, d_ff) * 0.02)
        self.experts_w2 = nn.Parameter(torch.randn(num_experts, d_ff, d_model) * 0.02)

        self.scale = 1.0 / math.sqrt(self.d_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        MoE transformer block.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        batch, seq_len, d_model = x.shape

        # Attention block
        residual = x
        x_norm = self.ln1(x)

        qkv = self.qkv_proj(x_norm).reshape(batch, seq_len, 3, self.num_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).reshape(batch, seq_len, d_model)
        out = self.out_proj(out)
        x = residual + out

        # MoE FFN block
        residual = x
        x_norm = self.ln2(x)
        x_flat = x_norm.reshape(-1, d_model)

        # Routing
        gate_logits = self.gate(x_flat)
        routing_weights, selected_experts = torch.topk(gate_logits, self.top_k, dim=-1)
        routing_weights = torch.nn.functional.softmax(routing_weights, dim=-1)

        # Expert computation
        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            for expert_id in range(self.num_experts):
                mask = selected_experts[:, k] == expert_id
                if mask.any():
                    expert_input = x_flat[mask]
                    hidden = torch.nn.functional.gelu(expert_input @ self.experts_w1[expert_id])
                    expert_output = hidden @ self.experts_w2[expert_id]
                    output[mask] += routing_weights[mask, k:k+1] * expert_output

        output = output.reshape(batch, seq_len, d_model)
        x = residual + output

        return x

batch_size = 16
seq_len = 1024
d_model = 2048
num_heads = 16
d_ff = 8192
num_experts = 8

def get_inputs():
    x = torch.rand(batch_size, seq_len, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_heads, d_ff, num_experts, 2]
