import torch
import torch.nn as nn


class MultiViewGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiViewGraphConv, self).__init__()
        # 1. 物理视图线性变换
        self.topo_conv = nn.Linear(in_channels, out_channels)
        # 2. 语义视图线性变换
        self.sem_conv = nn.Linear(in_channels, out_channels)
        # 3. Graph Transformer 视图
        self.gt_layer = nn.MultiheadAttention(embed_dim=out_channels, num_heads=4)

        self.fusion = nn.Linear(out_channels * 3, out_channels)

    def forward(self, x, adj_topo, adj_sem):
        # x: [Batch, Nodes, Features]
        # 物理流向特征
        out_topo = torch.matmul(adj_topo, self.topo_conv(x))
        # 语义相似度特征
        out_sem = torch.matmul(adj_sem, self.sem_conv(x))
        # 图变换器全局特征
        out_gt, _ = self.gt_layer(x, x, x)

        # 融合三个视图
        combined = torch.cat([out_topo, out_sem, out_gt], dim=-1)
        return self.fusion(combined)