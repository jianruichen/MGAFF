import os
from dataclasses import dataclass
from typing import List, Optional, Tuple
from zipfile import ZipFile

import numpy as np
import pytorch_lightning as pl
import torch
from comer.datamodule.dataset import CROHMEDataset
from PIL import Image
from torch import FloatTensor, LongTensor
from torch.utils.data.dataloader import DataLoader

from .vocab import vocab

Data = List[Tuple[str, Image.Image, List[str]]]

MAX_SIZE = 32e4  # change here accroading to your GPU memory


# load data
def data_iterator(
        data: Data,
        batch_size: int,
        batch_Imagesize: int = MAX_SIZE,
        maxlen: int = 200,
        maxImagesize: int = MAX_SIZE,
):
    fname_batch = []
    feature_batch = []
    label_batch = []
    feature_total = []
    label_total = []
    fname_total = []
    biggest_image_size = 0

    data.sort(key=lambda x: x[1].size[0] * x[1].size[1])

    i = 0
    for fname, fea, lab in data:
        size = fea.size[0] * fea.size[1]
        fea = np.array(fea)
        if size > biggest_image_size:
            biggest_image_size = size
        batch_image_size = biggest_image_size * (i + 1)
        if len(lab) > maxlen:
            print("sentence", i, "length bigger than", maxlen, "ignore")
        elif size > maxImagesize:
            print(
                f"image: {fname} size: {fea.shape[0]} x {fea.shape[1]} =  bigger than {maxImagesize}, ignore"
            )

        if batch_image_size > batch_Imagesize or i == batch_size:  # a batch is full
            fname_total.append(fname_batch)
            feature_total.append(feature_batch)
            label_total.append(label_batch)
            i = 0
            biggest_image_size = size
            fname_batch = []
            feature_batch = []
            label_batch = []
            fname_batch.append(fname)
            feature_batch.append(fea)
            label_batch.append(lab)
            i += 1
        else:
            fname_batch.append(fname)
            feature_batch.append(fea)
            label_batch.append(lab)
            i += 1

    # last batch
    fname_total.append(fname_batch)
    feature_total.append(feature_batch)
    label_total.append(label_batch)
    print("total ", len(feature_total), "batch data loaded")
    return list(zip(fname_total, feature_total, label_total))


import pickle  # 新增：导入pickle模块解析pkl文件
from PIL import Image  # 确保保留Image导入

import pickle  # 确保导入pickle
from PIL import Image

import pickle
from PIL import Image
import numpy as np  # 新增：若需要转换数组为Image

def extract_data(archive: ZipFile, dir_name: str) -> Data:
    """Extract all data need for a dataset from zip archive"""
    # 1. 读取caption.txt
    with archive.open(f"crohme/{dir_name}/caption.txt", "r") as f:
        captions = f.readlines()
    
    # 2. 读取images.pkl
    with archive.open(f"crohme/{dir_name}/images.pkl", "r") as f:
        pkl_data = f.read()
        images_dict = pickle.loads(pkl_data)
    
    data = []
    for line in captions:
        tmp = line.decode().strip().split()
        img_name = tmp[0]
        formula = tmp[1:]
        
        # 3. 类型检查与数据结构修正
        if img_name in images_dict:
            img_data = images_dict[img_name]
            # 情况1：如果img_data是numpy数组（常见），转换为PIL.Image
            if isinstance(img_data, np.ndarray):
                img = Image.fromarray(img_data).copy()
            # 情况2：如果img_data是Image对象，直接使用
            elif isinstance(img_data, Image.Image):
                img = img_data.copy()
            # 情况3：如果img_data是尺寸（int），则构造空Image（临时兜底）
            elif isinstance(img_data, int):
                # 用默认尺寸构造空白图，保证排序逻辑不报错
                img = Image.new('L', (img_data, img_data)).copy()
                print(f"警告：{img_name} 存储的是尺寸({img_data})，已构造空白图")
            else:
                print(f"警告：{img_name} 类型未知({type(img_data)})，跳过")
                continue
            # 核心：确保data元素结构是 (img_name, img, formula)
            data.append((img_name, img, formula))
        else:
            print(f"警告：{img_name} 不存在，跳过")
    
    print(f"Extract data from: {dir_name}, with data size: {len(data)}")
    return data
@dataclass
class Batch:
    img_bases: List[str]  # [b,]
    imgs: FloatTensor  # [b, 1, H, W]
    mask: LongTensor  # [b, H, W]
    indices: List[List[int]]  # [b, l]
    img_dct: FloatTensor  # [b, 1, H, W]

    def __len__(self) -> int:
        return len(self.img_bases)

    def to(self, device) -> "Batch":
        return Batch(
            img_bases=self.img_bases,
            imgs=self.imgs.to(device),
            mask=self.mask.to(device),
            indices=self.indices,
            img_dct=self.img_dct.to(device)
        )


def collate_fn(batch):
    assert len(batch) == 1
    batch = batch[0]
    fnames = batch[0]
    images_x = batch[1]
    seqs_y = [vocab.words2indices(x) for x in batch[2]]
    img_dct = batch[3]

    heights_x = [s.size(1) for s in images_x]
    widths_x = [s.size(2) for s in images_x]
    heights_dct = [s.size(1) for s in img_dct]
    widths_dct = [s.size(2) for s in img_dct]

    n_samples = len(heights_x)
    max_height_x = max(heights_x)
    max_width_x = max(widths_x)
    max_height_dct = max(heights_dct)
    max_width_dct = max(widths_dct)

    x = torch.zeros(n_samples, 1, max_height_x, max_width_x)
    x_mask = torch.ones(n_samples, max_height_x, max_width_x, dtype=torch.bool)
    x_dct = torch.zeros(n_samples, 1, max_height_dct, max_width_dct)
    for idx, s_x in enumerate(images_x):
        x[idx, :, : heights_x[idx], : widths_x[idx]] = s_x
        x_mask[idx, : heights_x[idx], : widths_x[idx]] = 0
    for idx, s_x in enumerate(img_dct):
        x_dct[idx, :, :heights_dct[idx], : widths_dct[idx]] = s_x

    return Batch(fnames, x, x_mask, seqs_y, x_dct)


def build_dataset(archive, folder: str, batch_size: int):
    """
    构建数据集迭代器，支持单个年份或all（合并2014/2016/2019）
    """
    # 处理all年份：转为三个年份的列表
    if folder == "all":
        folders = ["2014", "2016", "2019"]
    else:
        folders = [folder]
    
    # 循环读取多个年份的数据并合并
    all_data = []
    for f in folders:
        # 调用extract_data读取单个年份数据，追加到总数据中
        single_year_data = extract_data(archive, f)
        all_data.extend(single_year_data)
    
    # 返回数据迭代器
    return data_iterator(all_data, batch_size)


class CROHMEDatamodule(pl.LightningDataModule):
    def __init__(
            self,
            zipfile_path: str = f"{os.path.dirname(os.path.realpath(__file__))}/../../data.zip",
            test_year: str = "2014",
            train_batch_size: int = 8,
            eval_batch_size: int = 4,
            num_workers: int = 5,
            freq_remove_num: int = 3,
            scale_aug: bool = False,
            test_degradation: str = "none",
            test_severity: int = 0,
            degradation_seed: int = 2026,
    ) -> None:
        super().__init__()
        assert isinstance(test_year, str)
        self.zipfile_path = zipfile_path
        self.test_year = test_year
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.num_workers = num_workers
        self.freq_remove_num = freq_remove_num
        self.scale_aug = scale_aug
        self.test_degradation = test_degradation
        self.test_severity = test_severity
        self.degradation_seed = degradation_seed

        print(f"Load data from: {self.zipfile_path}")

    def setup(self, stage: Optional[str] = None) -> None:
        with ZipFile(self.zipfile_path) as archive:
            if stage == "fit" or stage is None:
                self.train_dataset = CROHMEDataset(
                    build_dataset(archive, "train", self.train_batch_size),
                    True,
                    self.scale_aug,
                    self.freq_remove_num
                )
                self.val_dataset = CROHMEDataset(
                    build_dataset(archive, self.test_year, self.eval_batch_size),
                    False,
                    self.scale_aug,
                    self.freq_remove_num
                )
            if stage == "test" or stage is None:
                self.test_dataset = CROHMEDataset(
                    build_dataset(archive, self.test_year, self.eval_batch_size),
                    False,
                    self.scale_aug,
                    self.freq_remove_num,
                    degradation=self.test_degradation,
                    severity=self.test_severity,
                    degradation_seed=self.degradation_seed,
                )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        ),

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )
