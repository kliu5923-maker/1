import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicGraphLearner(nn.Module):
    """数据驱动的动态邻接矩阵学习"""

    def __init__(self, hidden_dim, top_k=None):
        super().__init__()
        self.proj_q = nn.Linear(hidden_dim, hidden_dim)
        self.proj_k = nn.Linear(hidden_dim, hidden_dim)
        self.top_k = top_k

    def forward(self, x):
        """
        x: [B, N, H]
        return: [B, N, N] 邻接矩阵
        """
        Q = self.proj_q(x)
        K = self.proj_k(x)

        # 缩放点积注意力
        A = torch.matmul(Q, K.transpose(-1, -2)) / (x.shape[-1] ** 0.5)

        # 可选：稀疏化
        if self.top_k is not None and self.top_k < x.shape[1]:
            topk_val, topk_idx = torch.topk(A, self.top_k, dim=-1)
            mask = torch.zeros_like(A)
            mask.scatter_(-1, topk_idx, 1.0)
            A = A * mask + (1 - mask) * (-1e9)

        A = F.softmax(A, dim=-1)
        return A