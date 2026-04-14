import torch
import torch.nn as nn
import torch.nn.functional as F


class IndicatorAttention(nn.Module):
    """多头指标间注意力机制"""

    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        x: [B, N, C, H] — N个节点, C个指标
        在C维度做注意力
        """
        B, N, C, H = x.shape

        q = self.q(x).reshape(B, N, C, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k(x).reshape(B, N, C, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v(x).reshape(B, N, C, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        # [B, N, heads, C, head_dim]

        attn = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)  # [B, N, heads, C, head_dim]
        out = out.permute(0, 1, 3, 2, 4).reshape(B, N, C, H)
        out = self.out_proj(out)

        return self.norm(out + x)  # 残差+LayerNorm


class IndicatorAggregator(nn.Module):
    """指标维度的注意力池化"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1)
        )

    def forward(self, x):
        """
        x: [B, N, C, H] → [B, N, H]
        """
        weights = self.attn_pool(x).squeeze(-1)  # [B, N, C]
        weights = F.softmax(weights, dim=-1)
        out = torch.sum(x * weights.unsqueeze(-1), dim=2)
        return out