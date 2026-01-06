import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused Conv2d + BatchNorm + ReLU + Residual connection.
    Challenge: Optimize spatial operations with normalization and residual.
    Common in ResNet bottleneck blocks.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size//2)
        self.bn = nn.BatchNorm2d(out_channels)

        # Residual projection if needed
        self.use_residual_proj = (in_channels != out_channels) or (stride != 1)
        if self.use_residual_proj:
            self.residual_proj = nn.Conv2d(in_channels, out_channels, 1, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fused Conv + BN + ReLU + Residual.

        Args:
            x: (batch, in_channels, H, W)

        Returns:
            output: (batch, out_channels, H', W')
        """
        # Main path
        out = self.conv(x)
        out = self.bn(out)

        # Residual path
        if self.use_residual_proj:
            residual = self.residual_proj(x)
        else:
            residual = x

        # Fused addition + ReLU
        out = torch.relu(out + residual)

        return out

batch_size = 64
in_channels = 256
out_channels = 256
H = W = 56
kernel_size = 3

def get_inputs():
    x = torch.rand(batch_size, in_channels, H, W)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, 1]
