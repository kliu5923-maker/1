import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: [B, T, H]
        return x + self.pe[:, :x.size(1), :]


class TemporalEncoder(nn.Module):
    """Transformer时间编码器 + 位置编码"""

    def __init__(self, hidden_dim, num_heads=4, num_layers=2,
                 ff_dim=128, dropout=0.1, max_len=500):
        super().__init__()

        self.pos_encoder = PositionalEncoding(hidden_dim, max_len)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        """
        x: [B, T, H]
        return: [B, H] — 取最后时间步
        """
        x = self.pos_encoder(x)
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.norm(x[:, -1, :])  # 取最后时间步
        return x