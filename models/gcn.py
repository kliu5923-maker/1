import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        """
        x: [B, N, H]
        adj: [B, N, N]
        """
        support = torch.matmul(adj, x)
        out = self.linear(support)
        out = F.relu(out)
        return self.dropout(out)


class MultiLayerGCN(nn.Module):
    def __init__(self, hidden_dim, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GCNLayer(hidden_dim, hidden_dim, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, adj):
        residual = x
        for layer in self.layers:
            x = layer(x, adj)
        return x + residual  # 残差连接