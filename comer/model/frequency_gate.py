import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyAwareGating(nn.Module):
    """
    Spatial-Preserving Frequency Gating (SPFG)
    像素级频域增强模块 - 只输出频域增量

    核心思想：
        学习像素级权重，控制每个位置的频域贡献。
        只输出频域增强量，不重复叠加spatial特征。

    公式：
        weight = σ(Conv([F_s, F_f]))
        freq_enhance = (1 - weight) · F_f  # 频域增量

    设计优势：
        - 像素级精细控制
        - 只贡献频域增量，不破坏base特征
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()

        hidden_dim = max(in_channels // reduction, 8)

        # 卷积gate（像素级权重）
        self.conv1 = nn.Conv2d(in_channels * 2, hidden_dim, kernel_size=1)
        self.conv2 = nn.Conv2d(hidden_dim, in_channels, kernel_size=1)

        self.act = nn.GELU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, spatial_feat, freq_feat):
        """
        Args:
            spatial_feat: [B, H, W, D] - 空间域原始特征
            freq_feat:    [B, H, W, D] - 频域原始特征

        Returns:
            freq_enhance: [B, H, W, D] - 频域增强量 ((1-weight) * freq)
            weight: [B, D, H, W] - 像素级权重
        """
        B, H, W, D = spatial_feat.shape

        # [B,H,W,D] → [B,D,H,W]
        spatial_feat = spatial_feat.permute(0, 3, 1, 2)
        freq_feat = freq_feat.permute(0, 3, 1, 2)

        # 拼接计算像素级权重
        fusion = torch.cat([spatial_feat, freq_feat], dim=1)

        weight = self.conv2(self.act(self.conv1(fusion)))
        weight = self.sigmoid(weight)  # [B, D, H, W], 范围[0, 1]

        # 只输出频域增量: (1-weight) * freq
        # weight偏向spatial → (1-weight)偏向freq，保持鲁棒性
        freq_enhance = (1 - weight) * freq_feat  # [B, D, H, W]

        # 转回 [B, H, W, D]
        freq_enhance = freq_enhance.permute(0, 2, 3, 1)

        return freq_enhance, weight