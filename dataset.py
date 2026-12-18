import torchvision.transforms as tr
from torch.utils.data.dataset import Dataset
from .dct_transform import DCT
from .transforms import ScaleAugmentation, ScaleToLimitRange
import copy
import torch
import torchvision.transforms.functional as TF

K_MIN = 0.7
K_MAX = 1.4

H_LO = 16
H_HI = 256
W_LO = 16
W_HI = 1024


class CROHMEDataset(Dataset):
    def __init__(
        self,
        ds,
        is_train: bool,
        scale_aug: bool,
        freq_remove_num: int,
        degradation: str = "none",
        severity: int = 0,
        degradation_seed: int = 2026,
    ) -> None:
        super().__init__()
        self.ds = ds
        self.degradation = degradation
        self.severity = severity
        self.degradation_seed = degradation_seed
        if degradation not in {"none", "noise", "blur", "haze", "contrast"}:
            raise ValueError("Unsupported degradation: {}".format(degradation))
        if degradation != "none" and severity not in {1, 2, 3}:
            raise ValueError("severity must be 1, 2, or 3 for degraded evaluation")

        trans_list = []
        if is_train and scale_aug:
            trans_list.append(ScaleAugmentation(K_MIN, K_MAX))

        trans_list += [
            ScaleToLimitRange(w_lo=W_LO, w_hi=W_HI, h_lo=H_LO, h_hi=H_HI),
            tr.ToTensor(),
        ]
        self.transform = tr.Compose(trans_list)
        self.dct = DCT(block_size=8, freq_remove_num=freq_remove_num)

    def _degrade(self, image, sample_index, image_index):
        if self.degradation == "none":
            return image
        level = self.severity - 1
        if self.degradation == "noise":
            sigma = (0.03, 0.06, 0.10)[level]
            generator = torch.Generator()
            generator.manual_seed(
                self.degradation_seed + sample_index * 1009 + image_index
            )
            noise = torch.randn(image.size(), generator=generator) * sigma
            return (image + noise).clamp(0.0, 1.0)
        if self.degradation == "blur":
            kernel = (3, 5, 7)[level]
            sigma = (0.8, 1.2, 1.6)[level]
            return TF.gaussian_blur(image, [kernel, kernel], [sigma, sigma])
        if self.degradation == "haze":
            transmission = (0.85, 0.70, 0.55)[level]
            return (image * transmission + (1.0 - transmission)).clamp(0.0, 1.0)
        factor = (0.80, 0.60, 0.40)[level]
        return TF.adjust_contrast(image, factor)

    def __getitem__(self, idx):
        fname, img, caption = self.ds[idx]
        img = [self.transform(im) for im in img]
        img = [self._degrade(im, idx, j) for j, im in enumerate(img)]
        img_dct = copy.deepcopy(img)  # gain the copy of input image for DCT
        img_dct = [self.dct(x) for x in img_dct]
        return fname, img, caption, img_dct

    def __len__(self):
        return len(self.ds)

