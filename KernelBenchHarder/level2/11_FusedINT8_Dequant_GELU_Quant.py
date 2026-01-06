import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused INT8 dequantization + GELU + quantization pipeline.
    Challenge: Minimize data movement between quantized and float domains.
    """
    def __init__(self, d_model):
        super(Model, self).__init__()
        self.d_model = d_model
        self.input_scale = nn.Parameter(torch.tensor(0.01), requires_grad=False)
        self.output_scale = nn.Parameter(torch.tensor(0.01), requires_grad=False)

    def forward(self, x_int8: torch.Tensor) -> torch.Tensor:
        """
        Fused dequant + GELU + quant.

        Args:
            x_int8: INT8 tensor (batch, seq_len, d_model)

        Returns:
            INT8 output tensor
        """
        # Dequantize
        x_float = x_int8.float() * self.input_scale

        # GELU activation
        x_float = torch.nn.functional.gelu(x_float)

        # Quantize back to INT8
        x_int8_out = (x_float / self.output_scale).round().clamp(-128, 127).to(torch.int8)

        return x_int8_out

batch_size = 128
seq_len = 2048
d_model = 4096

def get_inputs():
    x_int8 = torch.randint(-128, 127, (batch_size, seq_len, d_model), dtype=torch.int8)
    return [x_int8]

def get_init_inputs():
    return [d_model]
