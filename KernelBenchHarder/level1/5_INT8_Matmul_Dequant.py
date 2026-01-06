import torch
import torch.nn as nn

class Model(nn.Module):
    """
    INT8 matrix multiplication with per-channel dequantization.
    Challenge: Optimize low-precision arithmetic and efficient dequantization.
    """
    def __init__(self, M, N, K):
        super(Model, self).__init__()
        self.M = M
        self.N = N
        self.K = K

        # Quantized weight matrix
        self.weight_int8 = nn.Parameter(torch.randint(-128, 127, (K, N), dtype=torch.int8), requires_grad=False)
        # Per-channel scales for dequantization
        self.scales = nn.Parameter(torch.rand(N) * 0.01, requires_grad=False)
        self.zero_points = nn.Parameter(torch.zeros(N), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute quantized matmul with dequantization.

        Args:
            x: Input tensor of shape (M, K) in float

        Returns:
            Output tensor of shape (M, N) in float
        """
        # Quantize input
        x_scale = x.abs().max() / 127.0
        x_int8 = (x / x_scale).round().clamp(-128, 127).to(torch.int8)

        # INT8 matmul
        out_int32 = torch.matmul(x_int8.float(), self.weight_int8.float())

        # Dequantize
        out = out_int32 * x_scale * self.scales.unsqueeze(0)
        return out

M = 4096
N = 4096
K = 4096

def get_inputs():
    x = torch.randn(M, K)
    return [x]

def get_init_inputs():
    return [M, N, K]
