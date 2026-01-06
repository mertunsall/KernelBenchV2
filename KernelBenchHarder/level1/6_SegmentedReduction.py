import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Segmented reduction (sum) with variable-length segments.
    Challenge: Handle irregular parallelism and dynamic segment boundaries.
    Common in graph neural networks and ragged tensor operations.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, data: torch.Tensor, segment_ids: torch.Tensor) -> torch.Tensor:
        """
        Perform segmented sum reduction.

        Args:
            data: Input data of shape (total_elements, d_model)
            segment_ids: Segment ID for each element (total_elements,)

        Returns:
            Reduced output of shape (num_segments, d_model)
        """
        num_segments = segment_ids.max().item() + 1
        d_model = data.shape[1]

        # Use scatter_add for segmented reduction
        output = torch.zeros(num_segments, d_model, device=data.device, dtype=data.dtype)
        output.scatter_add_(0, segment_ids.unsqueeze(1).expand(-1, d_model), data)
        return output

total_elements = 1000000
d_model = 512
num_segments = 10000

def get_inputs():
    data = torch.rand(total_elements, d_model)
    # Create variable-length segments
    segment_ids = torch.randint(0, num_segments, (total_elements,)).sort()[0]
    return [data, segment_ids]

def get_init_inputs():
    return []
