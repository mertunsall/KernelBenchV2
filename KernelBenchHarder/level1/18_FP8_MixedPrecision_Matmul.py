import torch
import torch.nn as nn

class Model(nn.Module):
    """
    FP8 mixed-precision matrix multiplication with dynamic scaling.
    Challenge: Handle low-precision arithmetic with H100-style FP8 formats.
    """
    def __init__(self, M, N, K):
        super(Model, self).__init__()
        self.M = M
        self.N = N
        self.K = K

        # Simulated FP8 weights (stored as float but quantized range)
        self.weight = nn.Parameter(torch.randn(K, N) * 0.02)
        self.scale_a = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.scale_b = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        FP8 matmul with dynamic scaling.

        Args:
            x: Input tensor (M, K) in FP32

        Returns:
            Output tensor (M, N) in FP32
        """
        # Simulate FP8 quantization (FP8 E4M3 range: ~-448 to 448)
        fp8_max = 448.0

        # Scale inputs to FP8 range
        x_scale = x.abs().max() / fp8_max
        w_scale = self.weight.abs().max() / fp8_max

        # Quantize (simulation - actual FP8 would use specialized dtypes)
        x_fp8 = (x / x_scale).clamp(-fp8_max, fp8_max)
        w_fp8 = (self.weight / w_scale).clamp(-fp8_max, fp8_max)

        # FP8 matmul (computed in higher precision then scaled back)
        out = torch.matmul(x_fp8, w_fp8)

        # Rescale output
        out = out * x_scale * w_scale

        return out

M = 4096
N = 4096
K = 4096

def get_inputs():
    x = torch.randn(M, K)
    return [x]

def get_init_inputs():
    return [M, N, K]
