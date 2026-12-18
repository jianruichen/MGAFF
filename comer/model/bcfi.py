import torch
import torch.nn as nn


class BidirectionalCrossFrequencyInteraction(nn.Module):
    """
    Bidirectional Cross-Frequency Interaction (Stable Version)
    - Multihead Cross Attention
    - Residual Scaling (gamma)
    - LayerNorm
    """

    def __init__(self, spatial_dim, num_heads=8):
        super().__init__()

        # Cross Attention
        self.spatial_to_freq = nn.MultiheadAttention(
            embed_dim=spatial_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.freq_to_spatial = nn.MultiheadAttention(
            embed_dim=spatial_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # LayerNorm
        self.norm_spatial = nn.LayerNorm(spatial_dim)
        self.norm_freq = nn.LayerNorm(spatial_dim)

        # Residual Scaling Parameter
        # 初始为0 → 不破坏原模型
        self.gamma_spatial = nn.Parameter(torch.zeros(1))
        self.gamma_freq = nn.Parameter(torch.zeros(1))

    def forward(self, spatial, freq):
        """
        spatial: [B, N, C]
        freq:    [B, N, C]
        """

        # ========= Spatial ← Frequency =========
        spatial_update, _ = self.spatial_to_freq(
            query=spatial,
            key=freq,
            value=freq
        )

        spatial = spatial + self.gamma_spatial * spatial_update
        spatial = self.norm_spatial(spatial)

        # ========= Frequency ← Spatial =========
        freq_update, _ = self.freq_to_spatial(
            query=freq,
            key=spatial,
            value=spatial
        )

        freq = freq + self.gamma_freq * freq_update
        freq = self.norm_freq(freq)

        return spatial, freq