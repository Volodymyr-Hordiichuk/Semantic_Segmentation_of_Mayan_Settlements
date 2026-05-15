# Semantic Segmentation of Mayan Settlements

Binary semantic segmentation of ancient Mayan settlement mounds from satellite imagery.  
The model classifies each pixel as **1** (mound present) or **0** (background).

**Best result:** FCN ResNet50 + Dice loss — Test Dice **0.5941**, Test IoU **0.4458**

---

## Overview

The target objects are Mayan mounds — small, rectangular earthen hills visible from satellite that do not fit the surrounding terrain. The region of interest is the Pacific coastline of Central America.

The dataset was built manually: candidate locations were sourced from public archaeological databases (databasin.org, mayamap.org), verified in Google Earth across multiple time frames (2003–2025), and annotated using Label Studio. Out of approximately 5000 documented sites, only ~500 fell within 50 km of the coastline, and only ~10% of those contained a clearly visible mound — resulting in **55 annotated image-mask pairs**.

---

## Project Structure

```
1/
├── train_deeplab.py              # Main training entry point
├── config.yaml                   # Central experiment configuration
├── requirements.txt              # Python dependencies
├── start.txt                     # Example commands for HPC/DGX cluster
│
├── segmentation/
│   ├── config.py                 # Seed, device, run directory helpers
│   ├── data.py                   # Image-mask pairing, splits, DataLoaders
│   ├── model.py                  # All supported model architectures
│   ├── training.py               # Loss functions, epoch loop, metrics
│   └── visualization.py         # Loss curve plot, prediction visualizations
│
├── explain_data_pipeline.py      # Generates a report of how data is split
├── export_experiments_to_excel.py # Aggregates all run metrics into Excel
│
├── optional/
│   └── explain_mask_format.py    # Inspects and visualises mask format
│
└── Data_next/                    # Dataset (not tracked in git)
    ├── X/                        # Satellite images  site<loc>_<time>.jpg
    └── Y/                        # Binary masks      site_<loc>.png
```

Each training run saves its outputs to `runs/<model_name>/<timestamp>/`:

```
runs/fcn_resnet50/20260509_221511/
├── best_model.pt       # Best model weights (by early-stopping metric)
├── config.yaml         # Exact config used for this run
├── metrics.yaml        # Train / val / test metrics
├── loss_curve.png      # Train vs val loss plot
└── test_samples/       # Prediction visualisations on the test set
```

---

## Setup

```bash
conda activate ailab
pip install -r requirements.txt
```

---

## Training

Run from the `1/` directory:

```bash
python train_deeplab.py
```

The configuration is read from `config.yaml`. A copy is saved to the run directory automatically for reproducibility.

---

## Configuration

Key options in `config.yaml`:

| Section | Key | Description |
|---------|-----|-------------|
| `model.name` | `fcn_resnet50` | Architecture — see supported list below |
| `model.pretrained_backbone` | `true` | Use ImageNet-pretrained backbone |
| `data.image_size` | `512` | Resize images to this square size |
| `data.resize_mode` | `square` | `square` / `native` / `custom` |
| `train.loss_name` | `bce` | Loss function — `bce`, `dice`, `bce_dice` |
| `train.pos_weight` | `24` | BCE positive class weight (for class imbalance) |
| `train.use_amp` | `true` | Mixed precision (fp16/bf16, CUDA only) |
| `train.early_stopping_patience` | `15` | Epochs without improvement before stopping |
| `data.stratify.enabled` | `true` | Stratified split by foreground pixel ratio |

### Supported Models

| Name | Backbone |
|------|----------|
| `deeplabv3_resnet50` | ResNet-50 |
| `deeplabv3_resnet101` | ResNet-101 |
| `fcn_resnet50` | ResNet-50 |
| `fcn_resnet101` | ResNet-101 |
| `lraspp_mobilenet_v3_large` | MobileNetV3-Large |
| `unet` | Custom encoder-decoder |
| `unet_smp` | ResNet-34 via segmentation-models-pytorch |

---

## Dataset Format

Images and masks follow a spatial-temporal naming convention:

- **Image:** `site<location>_<timeframe>.jpg` — e.g. `site42_10.jpg`
- **Mask:** `site_<location>.png` — e.g. `site_42.png`

One mask per location is shared across all its time frames. The data split is **location-aware** — all time frames of a given location go exclusively to train, val, or test — preventing data leakage.

---

## Metrics

Three metrics are reported per split:

| Metric | Description |
|--------|-------------|
| **IoU** | Intersection over Union |
| **Dice** | Dice coefficient (F1 score on pixels) |
| **Pixel Acc** | Overall pixel accuracy |

---

## Experiment Results

37 experiments were run across all 7 architectures. Top 5 by test Dice:

| Model | Loss | pos_weight | Test Dice | Test IoU |
|-------|------|-----------|-----------|---------|
| FCN ResNet50 | Dice | — | **0.5941** | **0.4458** |
| FCN ResNet50 | BCE | 24 | 0.5909 | 0.4390 |
| FCN ResNet50 | BCE+Dice | — | 0.5904 | 0.4450 |
| FCN ResNet50 | BCE | — | 0.5646 | 0.4049 |
| FCN ResNet101 | BCE | — | 0.5472 | 0.4049 |

Full results are in `experiments_20260509_222716.xlsx`. To regenerate it from stored runs:

```bash
python export_experiments_to_excel.py
```

---

## Utilities

**Explain data split:**
```bash
python explain_data_pipeline.py
# saves report to optional/data_pipeline_report.txt
```

**Inspect mask format:**
```bash
python optional/explain_mask_format.py
```

---

## HPC / DGX

See `start.txt` for the exact `srun` command used on the cluster:

```bash
srun --partition=dgx --cpus-per-task=20 --gres=shard:15 --time=03:00:00 --pty bash
conda activate ailab
cd ~/1
python train_deeplab.py
```

---

## Team

| Name | Contribution |
|------|-------------|
| Oleksandr Bodnar | Dataset, code, tests, documentation |
| Volodymyr Hordiichuk | Dataset, documentation |

---

## Notes

- FCN models outperform DeepLabV3 on this dataset
- Dice loss converges faster and generalises better than BCE
- Location-aware split and stratification are critical — without them, metrics are misleading
- 55 curated samples outperformed using all ~400 raw temporal slices
