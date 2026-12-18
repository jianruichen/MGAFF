# MGAFF

**Handwritten Mathematical Expression Recognition Based on Multi-Granularity Adaptive Frequency Domain Fusion**

Yuhao Wang, Jianrui Chen, Zhongshi Shao, and Peican Zhu

MGAFF converts a grayscale image of a handwritten mathematical expression into a sequence of LaTeX tokens. It combines spatial features with features computed from an 8 × 8 block discrete cosine transform (DCT).

This repository covers training and evaluation on the CoMER/MFH backbone. Use `ccff` for the full MGAFF model and `mfh` for the baseline. **You will need a prepared CROHME archive and a CUDA GPU to train.** The dataset and trained checkpoints are excluded from the release. Evaluation uses a checkpoint you supply or train locally.

## Results on CROHME

Expression recognition rate (ExpRate) is the percentage of predictions that match the complete reference token sequence. The table reports the mean ± sample standard deviation over seeds 7, 17, and 27 from Table 2 of the manuscript.

| Model | CROHME 2014 | CROHME 2016 | CROHME 2019 |
|---|---:|---:|---:|
| MFH (reproduced) | 62.98 ± 1.20 | 60.91 ± 1.39 | 63.16 ± 0.76 |
| **MGAFF** | **63.35 ± 0.92** | **62.80 ± 1.01** | **63.89 ± 1.50** |
| Mean gain (percentage points) | +0.37 | +1.89 | +0.72 |

The gain was most consistent on CROHME 2016. The paired 95% intervals included zero on CROHME 2014 and 2019. Table 1 of the paper uses a single MGAFF run and published baselines, so its values differ from the repeated-run comparison above.

## 1. Set up the environment

Run the commands below in Bash from the repository root. The training entry point uses the PyTorch Lightning 1.x CLI. The following setup targets Python 3.8 and the PyTorch 1.13 series with CUDA 11.7.

```bash
git clone https://github.com/jianruichen/MGAFF.git
cd MGAFF
conda create -n mgaff python=3.8 -y
conda activate mgaff
python -m pip install "pip<24.1" "setuptools<70" wheel
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install pytorch-lightning==1.4.9 torchmetrics==0.6.0 \
  "numpy<1.24" scipy "Pillow<10" tensorboard einops==0.3.0 \
  "jsonargparse[signatures]==3.17.0" opencv-python==4.5.4.60
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python train.py --help
```

Repeat the `export` command when starting a new shell in the repository root. This lets the evaluation scripts import the local `comer` package. If you use another CUDA build, install a matching pair of PyTorch and torchvision packages.

## 2. Prepare the data

Place a trusted, preprocessed archive named `data.zip` in the repository root. The loader reads it directly. The archive must contain these paths without an extra parent directory.

```text
data.zip
└── crohme/
    ├── train/   caption.txt  images.pkl
    ├── 2014/    caption.txt  images.pkl
    ├── 2016/    caption.txt  images.pkl
    └── 2019/    caption.txt  images.pkl
```

- **caption.txt** contains one expression per line. The first field is the image ID, followed by whitespace-separated LaTeX tokens. For example, `sample_001 x ^ { 2 } + 1`.
- **images.pkl** is a pickled dictionary keyed by the same image IDs. Each value should be a grayscale PIL image or a two-dimensional uint8 NumPy array. Only load archives from a trusted source.
- **Vocabulary** comes from [dictionary.txt](comer/datamodule/dictionary.txt). Keep the token order fixed when loading checkpoints. The loader computes DCT features online from the rendered images.

The archive used for the main experiments contained 8,834 training entries before image-size filtering. The three evaluation sets contained 986, 1,147, and 1,199 expressions, respectively. Check the archive layout and GPU availability before starting a long run.

```bash
python -m zipfile -l data.zip
python scripts/experiments/check_environment.py --data data.zip
```

**Validation split.** In [the data module](comer/datamodule/datamodule.py), `data.test_year` selects the validation folder during fitting. The example YAML files point to 2014. For an independent evaluation, add a held-out `crohme/valid/` folder with the same two files, exclude its examples from training and testing, and use `--data.test_year=valid` as below. Keep the split and selection rule identical for both methods. The commands illustrate this independent split. Exact replication of the paper requires the original validation split and run configurations.

## 3. Train a model

Start with a one-batch check using the complete model. This assumes the validation folder described above is present.

```bash
python train.py --config experiments/configs/ccff_seed7.yaml \
  --data.test_year=valid --trainer.fast_dev_run=true
```

Then train MGAFF and the matched MFH baseline separately.

```bash
python train.py --config experiments/configs/ccff_seed7.yaml --data.test_year=valid
python train.py --config experiments/configs/mfh_seed7.yaml --data.test_year=valid
```

The supplied MGAFF configuration uses one GPU, training batches of 8, evaluation batches of 4, and up to 300 epochs. Validation runs every two epochs. The checkpoint callback keeps the model with the highest `val_ExpRate`. Find the saved files with

```bash
find experiments/runs -name '*.ckpt'
```

For the three-seed comparison, repeat each training command with `seed17` and `seed27` in the filename. Use separate output directories for repeated experiments.

## 4. Evaluate a checkpoint

Set `CKPT` to the actual file returned by the previous step. This example evaluates one trained model on each test year without retraining.

```bash
CKPT="experiments/runs/ccff_seed7/checkpoints/REPLACE_WITH_FILENAME.ckpt"
for YEAR in 2014 2016 2019; do
  python scripts/experiments/evaluate_checkpoint.py \
    --checkpoint "$CKPT" --fusion-mode ccff --data data.zip \
    --year "$YEAR" --batch-size 4 \
    --output-dir "experiments/eval/ccff_seed7/$YEAR"
done
```

For MFH, change the checkpoint, set `--fusion-mode mfh`, and use `experiments/eval/mfh_seed7/$YEAR` as the output directory. Always match the fusion mode to the checkpoint.

| Output | How to read it |
|---|---|
| `summary.json` | Check `samples` first. Multiply `ExpRate`, `ExpRate_le1`, and `ExpRate_le2` by 100 for percentages. The last two allow at most one or two token edits. |
| `predictions.tsv` | One row per example with its ID, prediction, reference, edit distance, and available fusion statistics. |

## 5. Compare models and inspect errors

After evaluating both seed-7 models, compare predictions for the same sample IDs. The script reports paired results and structural groups, which can overlap.

```bash
python scripts/experiments/analyze_predictions.py \
  --baseline experiments/eval/mfh_seed7/2014/predictions.tsv \
  --proposed experiments/eval/ccff_seed7/2014/predictions.tsv \
  --output experiments/analysis/paired_2014_seed7.json
```

For gate analysis, evaluate again with batch size one to reduce the effect of padding. Save these predictions separately.

```bash
python scripts/experiments/evaluate_checkpoint.py \
  --checkpoint "$CKPT" --fusion-mode ccff --data data.zip \
  --year 2014 --batch-size 1 --output-dir experiments/gates/2014
python scripts/experiments/analyze_gates.py \
  --predictions experiments/gates/2014/predictions.tsv \
  --weight-trials 2000 --weight-perturbation 0.5 \
  --output experiments/analysis/gates_2014.json
```

For robustness tests on CROHME 2014, the following command evaluates three severity levels each of Gaussian noise, Gaussian blur, reduced contrast, and uniform veiling on GPU 0. Use the clean evaluation from step 4 as the reference.

```bash
bash scripts/experiments/robustness_suite.sh 0 ccff_seed7 "$CKPT" ccff data.zip
```

## How MGAFF works

The two paths operate on different inputs. [BCFI](comer/model/bcfi.py) exchanges spatial and frequency information by cross-attention. [FAG](comer/model/fag.py) scales the resulting frequency features with one coefficient per image. In parallel, [SPFG](comer/model/frequency_gate.py) uses the original feature maps to predict a retention weight at each location and channel. [CCFF](comer/model/comer.py) assigns the two candidates complementary weights per channel and adds their weighted sum to the spatial features through a learnable residual scale.

| Paper experiment | Configuration or entry point |
|---|---|
| Table 2, repeated runs | `experiments/configs/{ccff,mfh}_seed{7,17,27}.yaml`. [summarize_seeds.py](scripts/experiments/summarize_seeds.py) summarizes each method separately. For paired intervals, compute the MGAFF minus MFH difference within each seed first. |
| Table 4, fusion rules | Set `model.fusion_mode` to `sum`, `mean`, `norm_sum`, `scalar_mix`, or `ccff`. |
| Table 4(C), initialization | Use `sum` with seed 7 and set `model.residual_scale_init` to 0.05, 0.10, or 0.20. This parameter remains trainable. |
| Table 5, inference cost | [profile_model.py](scripts/experiments/profile_model.py) measures inference under the selected input and reports FLOPs for supported operations. |

The single-component runs in Table 3 used their respective implementations. Table 6 used a separate PosFormer adaptation. The main training commands above cover the CoMER/MFH experiments.

## Citation and acknowledgments

If you use this implementation, please cite the manuscript and acknowledge the upstream projects [MFH](https://github.com/Hryxyhe/MFH) and [CoMER](https://github.com/Green-Wood/CoMER).

```bibtex
@misc{wang_mgaff,
  title  = {Handwritten Mathematical Expression Recognition Based on Multi-Granularity Adaptive Frequency Domain Fusion},
  author = {Wang, Yuhao and Chen, Jianrui and Shao, Zhongshi and Zhu, Peican},
  url    = {https://github.com/jianruichen/MGAFF}
}
```
