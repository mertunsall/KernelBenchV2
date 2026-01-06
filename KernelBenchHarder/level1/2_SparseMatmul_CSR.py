import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Sparse matrix multiplication using CSR (Compressed Sparse Row) format.
    Challenge: Efficiently handle irregular memory access patterns.
    """
    def __init__(self, M, N, K, sparsity=0.9):
        super(Model, self).__init__()
        self.M = M
        self.N = N
        self.K = K

        # Create a sparse matrix
        dense = torch.rand(M, K)
        mask = torch.rand(M, K) > sparsity
        self.sparse_A = (dense * mask.float()).to_sparse_csr()

    def forward(self, B: torch.Tensor) -> torch.Tensor:
        """
        Compute C = A @ B where A is sparse (CSR format) and B is dense.

        Args:
            B: Dense matrix of shape (K, N)

        Returns:
            C: Result matrix of shape (M, N)
        """
        return torch.sparse.mm(self.sparse_A, B)

M = 8192
N = 4096
K = 8192
sparsity = 0.9

def get_inputs():
    B = torch.rand(K, N)
    return [B]

def get_init_inputs():
    return [M, N, K, sparsity]
