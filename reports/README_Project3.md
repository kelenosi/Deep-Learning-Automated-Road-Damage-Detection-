# Project 3 — Automated Road Damage Detection: Reproducibility Guide

## Overview

This repository contains the analysis and Quarto report for **Automated Road Damage Detection Using Deep Learning**. Using the [RDD2022 dataset](https://github.com/sekilab/RoadDamageDetector), the project investigates whether pretrained object detection models can identify and localize four categories of road surface damage across six countries.

YOLOv8n (single-stage detector) and Faster R-CNN with a MobileNetV3-320 FPN backbone (two-stage detector) are compared using common training, validation and test partitions. Input resolution and initial learning rate are varied for YOLO, with model selection based on validation performance.

**Main finding:** YOLOv8n achieved a held-out mAP50–95 of **0.1344**, compared with **0.0689** for Faster R-CNN. Reducing the initial YOLO learning rate from 0.001 to 0.0003 improved validation mAP by approximately 17.1% relative to the baseline. Both models require further development before operational deployment.

## 1. Repository Structure

The analysis assumes the following layout:

```text
Deep-Learning-Automated-Road-Damage-Detection/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── China_MotorBike/
│   │   ├── Czech/
│   │   ├── India/
│   │   ├── Japan/
│   │   ├── Norway/
│   │   └── United_States/
│   └── processed/
│       ├── images.csv
│       ├── boxes.csv
│       ├── splits.csv
│       └── yolo/
│           ├── dataset.yaml
│           ├── images/
│           └── labels/
├── notebooks/
│   ├── 01_inventory_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_splits.ipynb
│   ├── 04_train_models.ipynb
│   └── 05_evaluation.ipynb
├── results/
│   ├── figures/
│   ├── tables/
│   └── models/
└── reports/
    ├── 06_project_report.ipynb
    ├── road_damage_report.qmd
    └── road_damage_report.pdf
```

Each raw country directory must retain the original `train/images/` and `train/annotations/xmls/` structure. Generated datasets, model checkpoints and other large artifacts may be excluded from Git. Use the actual report filename if it differs in your checkout.

## 2. Software Dependencies

### Python and Jupyter

The notebooks use Python 3 (a Python 3.11 environment is recommended) and the following principal libraries:

- **NumPy and pandas:** data preparation and tabulation
- **Pillow:** image loading and preprocessing
- **scikit-learn:** grouped data partitioning
- **Matplotlib:** exploratory and evaluation figures
- **PyTorch and torchvision:** Faster R-CNN, training and inference
- **Ultralytics:** YOLOv8 training and inference
- **TorchMetrics and pycocotools:** object detection evaluation
- **PyYAML:** YOLO dataset configuration
- **Jupyter/IPython:** notebook execution and output display
- **tabulate:** Markdown table generation if using dynamic Quarto tables

From the repository root, install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

For GPU training, install compatible PyTorch and torchvision CUDA wheels using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). Verify that the selected notebook kernel uses the intended environment:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

Pretrained model weights require network access on the first run unless already cached. CPU execution is possible but may be substantially slower.

### Quarto and LaTeX

The final report is authored in [Quarto](https://quarto.org/docs/get-started/) and rendered as PDF using a LaTeX engine. If necessary, install TinyTeX:

```bash
quarto install tinytex
```

Quarto is installed separately from Python dependencies.

## 3. Dataset and Features

RDD2022 contains road images and Pascal VOC XML annotations from multiple countries. Unlike image classification, the task requires predicting both a damage category and its bounding box. The original labeled training images are used to construct the project's own partitions because the official test images do not provide the required ground truth.

| Property | Value |
|---|---:|
| Cleaned images | 29,123 |
| Cleaned damage instances | 42,661 |
| Geographic subsets | 6 |
| Target damage categories | 4 |
| Sampled images | 6,000 |
| Sampled damage instances | 9,207 |

| Damage code | Description | Cleaned instances |
|---|---|---:|
| D00 | Longitudinal crack | 22,046 |
| D10 | Transverse crack | 8,438 |
| D20 | Alligator crack | 6,936 |
| D40 | Pothole | 5,241 |

The models learn visual features directly from RGB images rather than relying on manually engineered predictors. Image dimensions, brightness, contrast, channel intensities, normalized bounding box areas and locations are examined during EDA to inform model development.

## 4. Reproducing the Analysis

Run the notebooks **in order** using the repository layout above. The notebooks locate the repository root by searching for `data/raw/`.

### Step 1 — Inventory and cleaning: `notebooks/01_inventory_cleaning.ipynb`

Read images and XML annotations; validate image dimensions, damage categories and bounding box coordinates; identify duplicate images using hashes; and exclude invalid records. Images containing unsupported annotation classes are excluded by the implemented cleaning logic. Valid images with no target boxes are retained as negative examples.

Export `data/processed/images.csv`, `data/processed/boxes.csv` and `results/tables/cleaning.csv`. The completed run retained 29,123 images and recorded 6,861 cleaning audit entries.

### Step 2 — Exploratory analysis: `notebooks/02_eda.ipynb`

Examine damage frequencies by country, image dimensions, brightness and contrast, bounding box sizes and locations, RGB intensity distributions, correlations, class co-occurrence and annotated examples.

Longitudinal cracks dominate the dataset. Alligator cracks have a median bounding box area of approximately 8.73% of the image, compared with 0.59% for potholes. Geographic and object-size differences motivate the resolution experiment and country-level evaluation.

Save all report figures to `results/figures/`. In the RGB histogram loop, save each channel under a unique filename (`red.png`, `green.png`, `blue.png`) rather than repeatedly overwriting `pixels.png`.

### Step 3 — Data partitioning: `notebooks/03_splits.ipynb`

Set `CAP = 1000` and `SEED = 42` to reproduce the reported sample. Sample 1,000 images per country and apply country-stratified grouped splitting, using blocks of 50 consecutive filename numbers as a proxy for related images. The target partition ratio is 60/20/20.

| Partition | Images | Damage instances |
|---|---:|---:|
| Training | 3,509 | 5,392 |
| Validation | 1,285 | 2,019 |
| Testing | 1,206 | 1,796 |
| **Total** | **6,000** | **9,207** |

Verify that identical image hashes do not cross partitions. Export `splits.csv`, copy partitioned images to the YOLO directory, convert XML-derived coordinates to normalized YOLO labels and generate `dataset.yaml`. Negative images receive empty label files. Both architectures use the same source partitions.

### Step 4 — Model training: `notebooks/04_train_models.ipynb`

Fine-tune pretrained YOLOv8n and Faster R-CNN models. The reported experiments use ten epochs per configuration. YOLO uses AdamW and varies image resolution and initial learning rate independently relative to the baseline.

| YOLO configuration | Resolution | Initial learning rate | Validation mAP50–95 |
|---|---:|---:|---:|
| `yolo_base` | 416 | 0.001 | 0.1139 |
| `yolo_resolution` | 640 | 0.001 | 0.1268 |
| `yolo_lr` | 416 | 0.0003 | **0.1334** |

Faster R-CNN uses the pretrained MobileNetV3-Large 320 FPN detector with its prediction head replaced for four damage categories plus background. The training loop uses AdamW with an initial learning rate of 0.0003. Retain the checkpoint with the highest validation mAP.

Export `results/tables/yolo_trials.csv`, `results/tables/faster_history.csv`, YOLO run histories and model checkpoints under `results/models/`. Select the best YOLO trial using validation mAP, not test results.

Batch sizes should match the final committed training notebook; smaller batches may be required on GPUs with limited memory. Changing them may affect the reproduced metrics.

### Step 5 — Model evaluation: `notebooks/05_evaluation.ipynb`

Load the selected YOLO checkpoint and best Faster R-CNN checkpoint. Evaluate both on the common 1,206-image holdout using TorchMetrics. Convert model-specific label indices to a common convention and calculate overall, country-level and class-level detection metrics.

Generate training curves, tuning comparisons, test performance figures and ground-truth versus predicted bounding box examples. Export `results/tables/test_metrics.csv` and `results/tables/per_class.csv`.

Ensure the evaluation notebook imports `torch` explicitly and saves the qualitative prediction figure as `results/figures/predictions.png`. The prediction examples are collected during inference; plotting them does not require additional inference while those examples remain in memory.

## 5. Rebuilding the Quarto PDF

**The report can be rendered without retraining either model** when the generated figures and referenced tables are available.

From the repository root:

```bash
quarto render reports/road_damage_report.qmd --to pdf
```

The PDF is written to `reports/`. The companion `06_project_report.ipynb` also assembles the saved outputs for review.

For a reproducible repository, the QMD should reference figures through `../results/figures/` and, where dynamic tables are used, read CSV files through `../results/tables/`. The portable report snapshot may instead contain a local `figures/` directory and static Markdown tables; update these references and tables when regenerating results.

| Exhibit | Expected path |
|---|---|
| Damage frequency by country | `results/figures/class_country.png` |
| Bounding box area | `results/figures/box_area.png` |
| RGB intensity distributions | `results/figures/red.png`, `green.png`, `blue.png` |
| YOLO hyperparameter comparison | `results/figures/tuning.png` |
| Selected YOLO learning curves | `results/figures/yolo_lr_learning.png` |
| Faster R-CNN learning curves | `results/figures/faster_learning.png` |
| Country-level performance | `results/figures/test_country.png` |
| Class-level performance | `results/figures/test_class.png` |
| Qualitative predictions | `results/figures/predictions.png` |
| Holdout metrics | `results/tables/test_metrics.csv` |
| Class-level metrics | `results/tables/per_class.csv` |

The original evaluation code uses `<trial>_learning.png` for YOLO learning curves, whereas the portable Quarto snapshot uses `<trial>.png`. Align the QMD references with the generated filenames. Check the final QMD for all required exhibits. If using Python-based dynamic tables, enable Quarto execution and select the appropriate Jupyter kernel; only lightweight reporting code should execute during rendering.

## 6. Evaluation Methodology and Main Results

Average precision (AP) summarizes precision-recall performance at a specified intersection-over-union (IoU) threshold. IoU measures the overlap between predicted and reference bounding boxes. mAP50–95 averages AP across classes and IoU thresholds from 0.50 to 0.95. mAR100 measures mean average recall with up to 100 detections per image.

| Holdout metric | YOLOv8n | Faster R-CNN |
|---|---:|---:|
| mAP50–95 | **0.1344** | 0.0689 |
| AP50 | **0.3278** | 0.1898 |
| AP75 | **0.0971** | 0.0360 |
| mAR100 | **0.3400** | 0.1462 |
| Seconds per image | **0.0292** | 0.0340 |

- **Hyperparameter tuning:** increasing resolution improved validation mAP, but the lower-learning-rate 416-pixel configuration performed best.
- **Learning curves:** YOLO training losses decreased alongside improving validation mAP. Faster R-CNN showed less consistent optimization, with fluctuating validation performance. Neither experiment establishes full convergence.
- **Class performance:** alligator cracks achieved the highest AP for both models (0.1845 for YOLO and 0.1425 for Faster R-CNN); potholes achieved the lowest (0.0729 and 0.0078).
- **Geographic performance:** detection performance varied substantially across countries, with the highest country-level mAP for China_MotorBike in both models.
- **Localization:** the reduction from AP50 to AP75 indicates that precise bounding box localization remains challenging.

The comparison reflects the implemented configurations and training budgets, not the maximum achievable performance of either architecture. Inference timings include different prediction-loop preprocessing operations and should not be interpreted as standardized deployment benchmarks.

## 7. Reproducibility Considerations

**Randomness:** The partitioning seed is 42. Training also uses seeded operations, but GPU kernels, software versions and data-loader behavior can introduce nondeterminism. Exact metric replication is not guaranteed.

**Data leakage:** Grouped splitting and hash checks reduce leakage. Filename groups are only proxies for related road segments; spatial independence cannot be guaranteed without explicit location identifiers.

**Sampling and cleaning:** Equal country sampling changes the original geographic distribution. Exclusion of images with unsupported annotation categories may introduce selection bias. The holdout represents the sampled dataset, not an independent external road network.

**Computational costs:** The reported run uses a reduced 6,000-image sample and ten epochs per configuration. GPU memory, batch size, image resolution and disk throughput affect runtime. On Windows/OneDrive, keep raw images locally available. Avoid changing partitions after examining holdout performance.

**Software environment:** Record the final package versions, CUDA/PyTorch configuration and training settings alongside the results. The exact executed training notebook was not available when this guide was prepared, so verify batch sizes against the committed version.

**Existing outputs:** Rendering from saved PNG/CSV artifacts reproduces the report presentation. Reproducing the full computational analysis requires the original dataset, notebook execution and regenerated artifacts. Static report tables and narrative must be reviewed if results change. Ensure that RGB histograms, learning-curve filenames and the prediction figure are generated by the notebooks rather than relying on manually extracted images.

## 8. Data Source and References

- Arya, D., et al. (2022). *RDD2022: A multi-national image dataset for automatic Road Damage Detection*. [arXiv:2209.08538](https://arxiv.org/abs/2209.08538).
- [Road Damage Detection dataset repository](https://github.com/sekilab/RoadDamageDetector).
- Ren, S., He, K., Girshick, R., & Sun, J. (2015). *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*. [arXiv:1506.01497](https://arxiv.org/abs/1506.01497).
- [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/).
- [Torchvision Faster R-CNN documentation](https://pytorch.org/vision/stable/models/faster_rcnn.html).
- [TorchMetrics Mean Average Precision](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html).
- [Quarto Documentation](https://quarto.org/docs/).
