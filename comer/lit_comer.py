import zipfile
from typing import List

import pytorch_lightning as pl
import torch.optim as optim
from torch import FloatTensor, LongTensor
import torch

from comer.datamodule import Batch, vocab
from comer.model.comer import CoMER
from comer.utils.utils import (
    ExpRateRecorder,
    Hypothesis,
    ce_loss,
    to_bi_tgt_out,
)


# =========================
# ✅ 新增：编辑距离
# =========================
def edit_distance(seq1, seq2):
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[m][n]


class LitCoMER(pl.LightningModule):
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
        beam_size: int,
        max_len: int,
        alpha: float,
        early_stopping: bool,
        temperature: float,
        learning_rate: float,
        patience: int,
        fusion_mode: str = "ccff",
        residual_scale_init: float = 0.1,
        log_fusion_diagnostics: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.comer_model = CoMER(
            d_model=d_model,
            growth_rate=growth_rate,
            num_layers=num_layers,
            num_mlp_layers=num_mlp_layers,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            dc=dc,
            cross_coverage=cross_coverage,
            self_coverage=self_coverage,
            fusion_mode=fusion_mode,
            residual_scale_init=residual_scale_init,
        )

        self.exprate_recorder = ExpRateRecorder()

        # ✅ 新增：用于 test 阶段统计
        self.test_results = []

    def forward(
        self, img: FloatTensor, img_mask: LongTensor, tgt: LongTensor, img_dct: FloatTensor
    ) -> FloatTensor:
        return self.comer_model(img, img_mask, tgt, img_dct)

    def training_step(self, batch: Batch, _):
        tgt, out = to_bi_tgt_out(batch.indices, self.device)
        out_hat = self(batch.imgs, batch.mask, tgt, batch.img_dct)

        loss = ce_loss(out_hat, out)
        self.log("train_loss", loss, on_step=False, on_epoch=True, sync_dist=True)

        return loss

    def on_after_backward(self) -> None:
        if not self.hparams.log_fusion_diagnostics:
            return
        modules = {
            "fag": getattr(self.comer_model, "fag", None),
            "spfg": getattr(self.comer_model, "spfg", None),
            "fusion": getattr(self.comer_model, "fusion", None),
        }
        for name, module in modules.items():
            if module is None:
                continue
            squared = None
            for parameter in module.parameters():
                if parameter.grad is None:
                    continue
                value = parameter.grad.detach().pow(2).sum()
                squared = value if squared is None else squared + value
            if squared is not None:
                self.log(
                    "grad_{}_norm".format(name),
                    squared.sqrt(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )

        for name, value in self.comer_model.last_aux.items():
            self.log(
                "fusion_{}".format(name),
                value.float().mean(),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

    def validation_step(self, batch: Batch, _):
        tgt, out = to_bi_tgt_out(batch.indices, self.device)
        out_hat = self(batch.imgs, batch.mask, tgt, batch.img_dct)

        loss = ce_loss(out_hat, out)
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        hyps = self.approximate_joint_search(batch.imgs, batch.mask, batch.img_dct)

        self.exprate_recorder([h.seq for h in hyps], batch.indices)
        self.log(
            "val_ExpRate",
            self.exprate_recorder,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )

    # =========================
    # ✅ 修改：test_step
    # =========================
    def test_step(self, batch: Batch, _):
        hyps = self.approximate_joint_search(batch.imgs, batch.mask, batch.img_dct)

        preds = [h.seq for h in hyps]
        gts = batch.indices

        # 记录 ExpRate（保持原逻辑）
        self.exprate_recorder(preds, gts)

        # ✅ 存储用于后处理
        self.test_results.append((preds, gts))

        return batch.img_bases, [vocab.indices2label(h.seq) for h in hyps]

    # =========================
    # ✅ 修改：test_epoch_end（核心）
    # =========================
    def test_epoch_end(self, test_outputs) -> None:
        total = 0
        correct = 0
        le_1 = 0
        le_2 = 0
        total_dist = 0

        for preds, gts in self.test_results:
            for pred, gt in zip(preds, gts):
                # ⚠️ 确保是 list[int]
                pred_seq = list(pred)
                gt_seq = list(gt)

                total += 1

                if pred_seq == gt_seq:
                    correct += 1

                dist = edit_distance(pred_seq, gt_seq)
                total_dist += dist

                if dist <= 1:
                    le_1 += 1
                if dist <= 2:
                    le_2 += 1

        exprate = correct / total
        acc1 = le_1 / total
        acc2 = le_2 / total
        avg_ed = total_dist / total

        print("\n================ Test Result ================")
        print(f"ExpRate: {exprate:.4f}")
        print(f"<=1:     {acc1:.4f}")
        print(f"<=2:     {acc2:.4f}")
        print(f"Avg ED:  {avg_ed:.4f}")
        print("============================================\n")

    def approximate_joint_search(
        self, img: FloatTensor, mask: LongTensor, img_dct: FloatTensor
    ) -> List[Hypothesis]:
        return self.comer_model.beam_search(img, mask, img_dct, **self.hparams)

    def configure_optimizers(self):
        optimizer = optim.SGD(
            self.parameters(),
            lr=self.hparams.learning_rate,
            momentum=0.9,
            weight_decay=1e-4,
        )

        reduce_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.25,
            patience=self.hparams.patience // self.trainer.check_val_every_n_epoch,
        )
        scheduler = {
            "scheduler": reduce_scheduler,
            "monitor": "val_ExpRate",
            "interval": "epoch",
            "frequency": self.trainer.check_val_every_n_epoch,
            "strict": True,
        }

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
