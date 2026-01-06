import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Fused window attention with cyclic shift (as in Swin Transformer).
    Challenge: Optimize window partitioning + shift + attention + reverse shift.
    """
    def __init__(self, d_model, num_heads, window_size=7, shift_size=3):
        super(Model, self).__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Window attention with shift.

        Args:
            x: (batch, H, W, d_model) where H, W are spatial dimensions

        Returns:
            output: (batch, H, W, d_model)
        """
        batch, H, W, d_model = x.shape

        # Cyclic shift
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        # Partition into windows
        x_windows = self.window_partition(x, self.window_size)  # (num_windows*batch, window_size*window_size, d_model)

        # QKV projection
        qkv = self.qkv_proj(x_windows)
        qkv = qkv.reshape(-1, self.window_size * self.window_size, 3, self.num_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        # Window attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = torch.nn.functional.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)

        # Reshape and project
        out = out.transpose(1, 2).reshape(-1, self.window_size * self.window_size, d_model)
        out = self.out_proj(out)

        # Reverse window partition
        out = self.window_reverse(out, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        return out

    def window_partition(self, x, window_size):
        """Partition into non-overlapping windows."""
        batch, H, W, C = x.shape
        x = x.view(batch, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)
        return windows

    def window_reverse(self, windows, window_size, H, W):
        """Reverse window partition."""
        batch = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(batch, H // window_size, W // window_size, window_size, window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(batch, H, W, -1)
        return x

batch_size = 8
H = W = 224
d_model = 768
num_heads = 12
window_size = 7
shift_size = 3

def get_inputs():
    x = torch.rand(batch_size, H, W, d_model)
    return [x]

def get_init_inputs():
    return [d_model, num_heads, window_size, shift_size]
