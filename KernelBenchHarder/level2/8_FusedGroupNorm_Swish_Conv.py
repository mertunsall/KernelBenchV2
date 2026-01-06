import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused GroupNorm + Swish + Conv2d pipeline.
    Challenge: Optimize normalization + activation + spatial convolution.
    Common in modern CNN architectures like EfficientNet.
    """
    def __init__(self, channels, num_groups=32, kernel_size=3):
        super(Model, self).__init__()
        self.gn = nn.GroupNorm(num_groups, channels)
        self.conv = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, groups=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fused GroupNorm + Swish + DepthwiseConv.

        Args:
            x: (batch, channels, H, W)

        Returns:
            output: (batch, channels, H, W)
        """
        # GroupNorm
        x = self.gn(x)

        # Swish activation
        x = x * torch.sigmoid(x)

        # Depthwise convolution
        x = self.conv(x)

        return x

batch_size = 32
channels = 256
H = W = 64
num_groups = 32

def get_inputs():
    x = torch.rand(batch_size, channels, H, W)
    return [x]

def get_init_inputs():
    return [channels, num_groups, 3]
