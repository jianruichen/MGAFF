from typing import Dict, List, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange
from torch import FloatTensor, LongTensor

from comer.utils.utils import Hypothesis

from .bcfi import BidirectionalCrossFrequencyInteraction
from .dct_encoder import DCTNet
from .decoder import Decoder
from .encoder import Encoder
from .fag import FrequencyAwareGating as FAG
from .frequency_gate import FrequencyAwareGating as SPFG


class FAB(nn.Module):
    """Fusion and Alignment Block from the original MFH implementation."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(in_dim * 2, 2, kernel_size=3, padding=1)
        self.v_x = nn.Parameter(torch.randn((1, in_dim, 1, 1)))
        self.v_y = nn.Parameter(torch.randn((1, in_dim, 1, 1)))

    def forward(self, x: FloatTensor, y: FloatTensor) -> FloatTensor:
        x = rearrange(x, "b h w d -> b d h w")
        y = rearrange(y, "b h w d -> b d h w")
        attmap = torch.sigmoid(self.conv(torch.cat((x, y), dim=1)))
        x = attmap[:, 0:1] * x * self.v_x
        y = attmap[:, 1:2] * y * self.v_y
        return rearrange(x + y, "b d h w -> b h w d")


class CompetitiveFusion(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(in_channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, in_channels * 2),
        )

    def forward(
        self, f_fag: FloatTensor, f_spfg: FloatTensor
    ) -> Tuple[FloatTensor, FloatTensor]:
        batch_size, _, _, channels = f_fag.shape
        fag_pool = f_fag.mean(dim=(1, 2))
        spfg_pool = f_spfg.mean(dim=(1, 2))
        weights = self.mlp(torch.cat((fag_pool, spfg_pool), dim=1))
        weights = F.softmax(weights.view(batch_size, 2, channels), dim=1)
        return (
            weights[:, 0].view(batch_size, 1, 1, channels),
            weights[:, 1].view(batch_size, 1, 1, channels),
        )


class CoMER(pl.LightningModule):
    """CoMER/MFH backbone with configurable fusion for controlled experiments."""

    VALID_FUSION_MODES = {
        "ccff",
        "mfh",
        "spatial_only",
        "fag_only",
        "spfg_only",
        "sum",
        "mean",
        "norm_sum",
        "scalar_mix",
    }

    def __init__(
        self,
        d_model: int,
        growth_rate: int,
        num_layers: int,
        num_mlp_layers: int,
        nhead: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        dc: int,
        cross_coverage: bool,
        self_coverage: bool,
        fusion_mode: str = "ccff",
        residual_scale_init: float = 0.1,
    ):
        super().__init__()
        if fusion_mode not in self.VALID_FUSION_MODES:
            raise ValueError(
                "Unknown fusion_mode {!r}; choose from {}".format(
                    fusion_mode, sorted(self.VALID_FUSION_MODES)
                )
            )

        self.fusion_mode = fusion_mode
        self.encoder = Encoder(
            d_model=d_model, growth_rate=growth_rate, num_layers=num_layers
        )
        self.dct_encoder = DCTNet(
            d_model=d_model, num_mlp_layers=num_mlp_layers
        )
        self.decoder = Decoder(
            d_model=d_model,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            dc=dc,
            cross_coverage=cross_coverage,
            self_coverage=self_coverage,
        )

        if fusion_mode == "mfh":
            self.FAB = FAB(in_dim=d_model)
        elif fusion_mode != "spatial_only":
            if fusion_mode != "spfg_only":
                self.cfi = BidirectionalCrossFrequencyInteraction(d_model)
                self.fag = FAG(d_model)
            if fusion_mode != "fag_only":
                self.spfg = SPFG(d_model)
            if fusion_mode == "ccff":
                self.fusion = CompetitiveFusion(d_model)
            elif fusion_mode == "norm_sum":
                self.fag_norm = nn.LayerNorm(d_model)
                self.spfg_norm = nn.LayerNorm(d_model)
            elif fusion_mode == "scalar_mix":
                self.mix_logit = nn.Parameter(torch.zeros(1))
            self.scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

        self.last_aux: Dict[str, FloatTensor] = {}

    @staticmethod
    def _candidate_statistics(
        spatial: FloatTensor,
        freq: FloatTensor,
        f_fag: FloatTensor,
        f_spfg: FloatTensor,
        delta: FloatTensor,
        gamma: FloatTensor,
        w_fag: FloatTensor,
        w_spfg: FloatTensor,
    ) -> Dict[str, FloatTensor]:
        reduce_dims = (1, 2, 3)
        flat_fag = f_fag.reshape(f_fag.size(0), -1)
        flat_spfg = f_spfg.reshape(f_spfg.size(0), -1)
        return {
            "gamma": gamma.reshape(gamma.size(0), -1).mean(dim=1),
            "w_fag_mean": w_fag.reshape(w_fag.size(0), -1).mean(dim=1),
            "w_spfg_mean": w_spfg.reshape(w_spfg.size(0), -1).mean(dim=1),
            "ccff_margin_mean": (w_fag - w_spfg)
            .abs()
            .reshape(w_fag.size(0), -1)
            .mean(dim=1),
            "spatial_rms": spatial.pow(2).mean(dim=reduce_dims).sqrt(),
            "freq_rms": freq.pow(2).mean(dim=reduce_dims).sqrt(),
            "fag_rms": f_fag.pow(2).mean(dim=reduce_dims).sqrt(),
            "spfg_rms": f_spfg.pow(2).mean(dim=reduce_dims).sqrt(),
            "delta_rms": delta.pow(2).mean(dim=reduce_dims).sqrt(),
            "candidate_cosine": F.cosine_similarity(flat_fag, flat_spfg, dim=1),
        }

    def _adaptive_delta(
        self, feature: FloatTensor, dct_feature: FloatTensor
    ) -> FloatTensor:
        batch_size, height, width, channels = feature.shape
        zero = feature.new_zeros(batch_size)
        one = feature.new_ones(batch_size, 1, 1, 1)

        if self.fusion_mode != "spfg_only":
            spatial_cfi = feature.reshape(batch_size, height * width, channels)
            freq_cfi = dct_feature.reshape(batch_size, height * width, channels)
            spatial_cfi, freq_cfi = self.cfi(spatial_cfi, freq_cfi)
            spatial_cfi = spatial_cfi.reshape(batch_size, height, width, channels)
            freq_cfi = freq_cfi.reshape(batch_size, height, width, channels)
            f_fag, gamma = self.fag(spatial_cfi, freq_cfi)
        else:
            f_fag, gamma = torch.zeros_like(feature), zero

        if self.fusion_mode != "fag_only":
            f_spfg, _ = self.spfg(feature, dct_feature)
        else:
            f_spfg = torch.zeros_like(feature)

        if self.fusion_mode == "ccff":
            w_fag, w_spfg = self.fusion(f_fag, f_spfg)
            delta = w_fag * f_fag + w_spfg * f_spfg
        elif self.fusion_mode == "fag_only":
            w_fag, w_spfg = one, torch.zeros_like(one)
            delta = f_fag
        elif self.fusion_mode == "spfg_only":
            w_fag, w_spfg = torch.zeros_like(one), one
            delta = f_spfg
        elif self.fusion_mode == "sum":
            w_fag, w_spfg = one, one
            delta = f_fag + f_spfg
        elif self.fusion_mode == "mean":
            w_fag = w_spfg = one * 0.5
            delta = 0.5 * (f_fag + f_spfg)
        elif self.fusion_mode == "norm_sum":
            w_fag = w_spfg = one * 0.5
            delta = 0.5 * (self.fag_norm(f_fag) + self.spfg_norm(f_spfg))
        elif self.fusion_mode == "scalar_mix":
            scalar = torch.sigmoid(self.mix_logit).view(1, 1, 1, 1)
            w_fag = one * scalar
            w_spfg = one * (1.0 - scalar)
            delta = w_fag * f_fag + w_spfg * f_spfg
        else:
            raise RuntimeError("Unsupported adaptive fusion mode")

        self.last_aux = {
            key: value.detach()
            for key, value in self._candidate_statistics(
                feature,
                dct_feature,
                f_fag,
                f_spfg,
                delta,
                gamma,
                w_fag,
                w_spfg,
            ).items()
        }
        return delta

    def _encode(self, img, img_mask, img_dct):
        feature, mask = self.encoder(img, img_mask)
        if self.fusion_mode == "spatial_only":
            self.last_aux = {}
            return feature, mask

        dct_feature = self.dct_encoder(img_dct, mask)
        if self.fusion_mode == "mfh":
            feature = feature + self.FAB(feature, dct_feature)
            self.last_aux = {}
        else:
            delta = self._adaptive_delta(feature, dct_feature)
            feature = feature + self.scale * delta
        return feature, mask

    def forward(
        self,
        img: FloatTensor,
        img_mask: LongTensor,
        tgt: LongTensor,
        img_dct: FloatTensor,
    ) -> FloatTensor:
        feature, mask = self._encode(img, img_mask, img_dct)
        feature = torch.cat((feature, feature), dim=0)
        mask = torch.cat((mask, mask), dim=0)
        return self.decoder(feature, mask, tgt)

    def beam_search(
        self,
        img: FloatTensor,
        img_mask: LongTensor,
        img_dct: FloatTensor,
        beam_size: int,
        max_len: int,
        alpha: float,
        early_stopping: bool,
        temperature: float,
        **kwargs,
    ) -> List[Hypothesis]:
        feature, mask = self._encode(img, img_mask, img_dct)
        return self.decoder.beam_search(
            [feature],
            [mask],
            beam_size,
            max_len,
            alpha,
            early_stopping,
            temperature,
        )
