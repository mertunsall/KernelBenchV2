import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Vision Transformer block with patch embeddings and multi-head attention.
    Challenge: Optimize spatial attention for vision tasks.
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, d_model=768, num_heads=12, d_ff=3072):
        super(Model, self).__init__()
        self.patch_size = patch_size
        num_patches = (img_size // patch_size) ** 2

        # Patch embedding
        self.patch_embed = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Transformer block
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (batch, d_model, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)  # (batch, num_patches, d_model)

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # Add position embedding
        x = x + self.pos_embed

        # Transformer block
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x))[0]
        x = x + self.mlp(self.ln2(x))

        return x

batch_size = 32
img_size = 224
patch_size = 16
in_channels = 3
d_model = 768

def get_inputs():
    x = torch.rand(batch_size, in_channels, img_size, img_size)
    return [x]

def get_init_inputs():
    return [img_size, patch_size, in_channels, d_model, 12, 3072]
