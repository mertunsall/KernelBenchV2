import torch
import torch.nn as nn
import math

class Model(nn.Module):
    """
    Fused gradient clipping + AdamW update.
    Challenge: Optimize the full optimizer step including clipping in one kernel.
    """
    def __init__(self, param_shapes, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, max_grad_norm=1.0):
        super(Model, self).__init__()
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm

        # Optimizer state
        self.exp_avg = [torch.zeros(shape) for shape in param_shapes]
        self.exp_avg_sq = [torch.zeros(shape) for shape in param_shapes]
        self.step = 0

    def forward(self, params: list, grads: list) -> list:
        """
        Fused gradient clipping + AdamW step.

        Args:
            params: List of parameter tensors
            grads: List of gradient tensors

        Returns:
            Updated parameters
        """
        self.step += 1

        # Compute global gradient norm
        total_norm = torch.sqrt(sum(grad.pow(2).sum() for grad in grads))

        # Clip gradients
        clip_coef = self.max_grad_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            grads = [grad * clip_coef for grad in grads]

        # AdamW update
        updated_params = []
        for i, (param, grad) in enumerate(zip(params, grads)):
            # Weight decay
            param = param * (1 - self.lr * self.weight_decay)

            # Update moments
            self.exp_avg[i] = self.beta1 * self.exp_avg[i] + (1 - self.beta1) * grad
            self.exp_avg_sq[i] = self.beta2 * self.exp_avg_sq[i] + (1 - self.beta2) * grad ** 2

            # Bias correction
            bias_correction1 = 1 - self.beta1 ** self.step
            bias_correction2 = 1 - self.beta2 ** self.step

            step_size = self.lr / bias_correction1
            bias_correction2_sqrt = math.sqrt(bias_correction2)

            # Update parameters
            param = param - step_size * self.exp_avg[i] / (self.exp_avg_sq[i].sqrt() / bias_correction2_sqrt + self.eps)
            updated_params.append(param)

        return updated_params

# Multiple parameter tensors of different shapes
param_shapes = [(2048, 2048), (2048,), (4096, 2048), (4096,)]

def get_inputs():
    params = [torch.randn(shape) * 0.02 for shape in param_shapes]
    grads = [torch.randn(shape) * 0.01 for shape in param_shapes]
    return [params, grads]

def get_init_inputs():
    return [param_shapes]
