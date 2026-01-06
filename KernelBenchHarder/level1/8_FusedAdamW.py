import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Fused AdamW optimizer step for a single parameter.
    Challenge: Fuse all optimizer operations into a single kernel.
    """
    def __init__(self, param_size, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super(Model, self).__init__()
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        # Optimizer state
        self.register_buffer('exp_avg', torch.zeros(param_size))
        self.register_buffer('exp_avg_sq', torch.zeros(param_size))
        self.register_buffer('step', torch.tensor(0))

    def forward(self, param: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        """
        Perform one AdamW step.

        Args:
            param: Parameter tensor
            grad: Gradient tensor

        Returns:
            Updated parameter
        """
        self.step += 1

        # Apply weight decay
        param = param * (1 - self.lr * self.weight_decay)

        # Update biased first moment estimate
        self.exp_avg = self.beta1 * self.exp_avg + (1 - self.beta1) * grad

        # Update biased second raw moment estimate
        self.exp_avg_sq = self.beta2 * self.exp_avg_sq + (1 - self.beta2) * grad ** 2

        # Bias correction
        bias_correction1 = 1 - self.beta1 ** self.step
        bias_correction2 = 1 - self.beta2 ** self.step

        step_size = self.lr / bias_correction1
        bias_correction2_sqrt = math.sqrt(bias_correction2)

        # Update parameters
        param = param - step_size * self.exp_avg / (self.exp_avg_sq.sqrt() / bias_correction2_sqrt + self.eps)

        return param

import math
param_size = (4096, 4096)

def get_inputs():
    param = torch.randn(param_size) * 0.02
    grad = torch.randn(param_size) * 0.01
    return [param, grad]

def get_init_inputs():
    return [param_size]
