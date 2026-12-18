import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyAwareGating(nn.Module):
    """
    Frequency-Aware Gating (FAG) Module
    样本级自适应融合 - 输出标量权重γ

    核心思想：
        通过全局平均池化提取样本的全局统计特征，
        学习一个标量权重γ来控制频域特征的整体贡献比例。

    公式：
        Z_s = GAP(F_s), Z_f = GAP(F_f)
        Z = Concat(Z_s, Z_f)
        γ = σ(FC(Z))  # 标量权重 ∈ [0, 1]
        F_f^gate = γ · F_f
        F^fag = F_s + F_f^gate

    设计优势：
        - 标量设计：降低模型复杂度，避免与后续SPFG重复学习
        - 样本自适应：不同复杂度的样本学习不同的γ值
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()

        hidden_dim = max(in_channels // reduction, 8)

        # FC层用于学习标量权重
        self.fc1 = nn.Linear(in_channels * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)  # 输出标量

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, spatial_feat, freq_feat):
        """
        Args:
            spatial_feat: [B, H, W, D] - 空间域特征 (CFI输出)
            freq_feat:    [B, H, W, D] - 频域特征 (CFI输出)

        Returns:
            freq_enhance: [B, H, W, D] - 频域增强量 (gamma * freq)
            gamma: [B, 1] - 样本级权重
        """
        B, H, W, D = spatial_feat.shape

        # 转换为 [B, D, H, W]
        spatial_feat = spatial_feat.permute(0, 3, 1, 2)
        freq_feat = freq_feat.permute(0, 3, 1, 2)

        # 全局平均池化
        spatial_pool = F.adaptive_avg_pool2d(spatial_feat, 1).view(B, D)
        freq_pool = F.adaptive_avg_pool2d(freq_feat, 1).view(B, D)

        # 拼接两个域的全局特征
        concat = torch.cat([spatial_pool, freq_pool], dim=1)  # [B, 2D]

        # 学习标量权重γ
        gamma = self.fc2(self.relu(self.fc1(concat)))  # [B, 1]
        gamma = self.sigmoid(gamma)  # [B, 1], 范围[0, 1]

        # 只输出频域增强量: freq_enhance = γ · freq
        freq_enhance = gamma.view(B, 1, 1, 1) * freq_feat  # [B, D, H, W]

        # 转回 [B, H, W, D]
        freq_enhance = freq_enhance.permute(0, 2, 3, 1)

        return freq_enhance, gamma