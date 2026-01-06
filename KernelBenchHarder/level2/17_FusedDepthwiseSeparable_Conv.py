import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused depthwise-separable convolution with normalization and activation.
    Challenge: Optimize the depthwise + pointwise convolution pipeline.
    Common in MobileNet, EfficientNet architectures.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, expansion_factor=6):
        super(Model, self).__init__()
        hidden_dim = in_channels * expansion_factor

        # Expansion
        self.expand_conv = nn.Conv2d(in_channels, hidden_dim, 1, bias=False)
        self.expand_bn = nn.BatchNorm2d(hidden_dim)

        # Depthwise
        self.depthwise_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride,
                                        padding=kernel_size//2, groups=hidden_dim, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(hidden_dim)

        # Projection
        self.project_conv = nn.Conv2d(hidden_dim, out_channels, 1, bias=False)
        self.project_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fused MBConv block: expand + depthwise + project.

        Args:
            x: (batch, in_channels, H, W)

        Returns:
            output: (batch, out_channels, H, W)
        """
        # Expansion
        out = self.expand_conv(x)
        out = self.expand_bn(out)
        out = torch.nn.functional.relu6(out)

        # Depthwise
        out = self.depthwise_conv(out)
        out = self.depthwise_bn(out)
        out = torch.nn.functional.relu6(out)

        # Projection
        out = self.project_conv(out)
        out = self.project_bn(out)

        return out

batch_size = 32
in_channels = 64
out_channels = 128
H = W = 112

def get_inputs():
    x = torch.rand(batch_size, in_channels, H, W)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, 3, 1, 6]
