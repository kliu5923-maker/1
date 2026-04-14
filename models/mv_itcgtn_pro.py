import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicGraph(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj_q = nn.Linear(hidden_dim, hidden_dim)
        self.proj_k = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        Q = self.proj_q(x)
        K = self.proj_k(x)
        A = torch.matmul(Q, K.transpose(-1, -2)) / (x.shape[-1] ** 0.5)
        return F.softmax(A, dim=-1)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        return self.dropout(F.relu(self.linear(torch.matmul(adj, x))))


class IndicatorAttention(nn.Module):
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, N, C, H = x.shape
        q = self.q(x).reshape(B, N, C, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k(x).reshape(B, N, C, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v(x).reshape(B, N, C, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        attn = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        attn = self.dropout(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2, 4).reshape(B, N, C, H)
        return self.norm(self.out_proj(out) + x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        import math
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class MV_ITCGTN_Pro(nn.Module):
    def __init__(self, num_nodes=8, num_features=7, vmd_k=6,
                 hidden_dim=64, out_steps=7, target_features=4,
                 num_heads=4, dropout=0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.out_steps = out_steps
        self.target_features = target_features

        # 1. VMD Embedding
        self.vmd_embed = nn.Sequential(
            nn.Linear(vmd_k, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout)
        )

        # 2. 位置编码 + Transformer
        self.pos_encoder = PositionalEncoding(hidden_dim, max_len=200)
        self.temporal_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout, batch_first=True
            ),
            num_layers=2
        )

        # 3. 指标注意力
        self.indicator_attn = IndicatorAttention(hidden_dim, num_heads, dropout)

        # 4. 指标聚合（注意力池化）
        self.indicator_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1)
        )

        # 5. 动态图
        self.graph_learner = DynamicGraph(hidden_dim)

        # 6. GCN（2层+残差）
        self.gcn1 = GCNLayer(hidden_dim, hidden_dim, dropout)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim, dropout)

        # 7. 融合
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 8. 逐节点解码
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, target_features * out_steps)
        )

    def forward(self, x):
        B, N, C, K, T = x.shape
        H = self.hidden_dim

        # Step1: VMD Embedding
        x = x.permute(0, 1, 2, 4, 3)       # [B, N, C, T, K]
        x = self.vmd_embed(x)                # [B, N, C, T, H]

        # Step2: Transformer时间编码
        x_flat = x.reshape(B * N * C, T, H)
        x_flat = self.pos_encoder(x_flat)
        x_flat = self.temporal_encoder(x_flat)
        x_t = x_flat[:, -1, :].reshape(B, N, C, H)

        # Step3: 指标注意力
        x_attn = self.indicator_attn(x_t)    # [B, N, C, H]

        # Step4: 注意力池化聚合指标
        weights = self.indicator_pool(x_attn).squeeze(-1)  # [B, N, C]
        weights = F.softmax(weights, dim=-1)
        x_node = torch.sum(x_attn * weights.unsqueeze(-1), dim=2)  # [B, N, H]

        # Step5: 动态图
        adj = self.graph_learner(x_node)     # [B, N, N]

        # Step6: GCN
        x_gcn = self.gcn1(x_node, adj)
        x_gcn = self.gcn2(x_gcn, adj) + x_node  # 残差

        # Step7: 融合
        x_fused = self.fusion(torch.cat([x_node, x_gcn], dim=-1))

        # Step8: 解码
        out = self.decoder(x_fused)          # [B, N, target*horizon]
        out = out.reshape(B, N, self.target_features, self.out_steps)

        return out  # [B, 8, 4, 7]


if __name__ == "__main__":
    model = MV_ITCGTN_Pro()
    x = torch.randn(2, 8, 7, 6, 30)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")