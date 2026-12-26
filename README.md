# Fine-Grained Animal Recognition

Computer Vision Fall 2026 project (**Team `AI_4`**, Artificial Intelligence). Given an image, the system predicts the parent class (**bird**, **cat**, or **dog**), runs 4-class semantic segmentation and bird object detection, and identifies the exact subclass across **195 bird species**, **9 cat breeds**, and **21 dog breeds**. It also supports open-set anchor matching for unseen bird species.

Full report: [docs/report_v2.pdf](docs/report_v2.pdf) · [docs/report_v2.docx](docs/report_v2.docx)

---

## Pipeline Overview

```mermaid
flowchart LR
    A[Input image] --> B["Stage 1: bird / cat / dog\nConvNeXt-Tiny (224 px)"]
    A --> S["Stage 2a Segmentation\nUNet++ EffV2-M (640 px) + SegFormer-B2 (512 px)\n0.55/0.45 MS-TTA ensemble"]
    B -->|bird| D["Stage 2b Detection\nYOLO26x (768 px, TTA)"]
    D --> C1[Cropped bird]
    S --> C2["Segmented bird\n(black background)"]
    C1 --> F1["Stage 3a Bird (scratch)\nResNet-12 (256 px)"]
    C2 --> F2["Stage 3a Bird (scratch)\nResNet-12 (288 px)"]
    F1 --> R["Bird species\n(195 cls + open-set)"]
    F2 --> R
    B -->|cat / dog| C3["Segmented animal\n(black background)"]
    S --> C3
    C3 --> G["Stage 3b Breeds\n3-fold EVA-02-L (448 px) + DINOv2-L (392 px)\nFineGrainedBreedNet, 6-view TTA"]
    G --> Q["Cat / dog breed\n(30 breeds)"]
```

Each pipeline run writes `<image>.txt` (line 1: `bird` / `cat` / `dog`, line 2: subclass), the 4-class mask `<image>_segmentation.png`, and for birds the bounding-box overlay `<image>_detection.jpg`.

---

## Dataset

All stages share one stratified **80 / 20 train / validation split** (`SEED = 42`) across **17,264 images** and **225 subclasses** (zero validation leakage):

| Group | Subclasses | Train (79.92%) | Val (20.08%) | Total |
|---|---:|---:|---:|---:|
| Bird | 195 | 9,129 | 2,302 | 11,431 |
| Cat | 9 | 1,369 | 345 | 1,714 |
| Dog | 21 | 3,300 | 819 | 4,119 |
| **Total** | **225** | **13,798** | **3,466** | **17,264** |

- **Stage-3 internal sub-splits (val untouched):** Birds use 147 base (127 train + 20 select) / 48 novel unseen species for few-shot/open-set evaluation. Cats and dogs use 3-fold `StratifiedKFold` on the 4,669 training images (1,164 val strictly held out).

---

## Verified Final Results

### End-to-End Validation (Zero Ground-Truth Leakage)

Evaluated on all **3,466** held-out validation images on an RTX 3050 Laptop GPU (4 GB VRAM, peak `1,813 MB`, total runtime **53.8 min** / `930.5 ms/img`; log: [`06_full_pipeline_end_to_end_rtx3050.txt`](logs/06_full_pipeline_end_to_end_rtx3050.txt)):

| Configuration | Exact Match | Macro-F1 | Weighted-F1 | Macro P / R |
|---|---:|---:|---:|---:|
| **Bird = Seg, Pet = Seg** | **90.57% (3,139 / 3,466)** | **87.93%** | **90.44%** | **88.69% / 88.11%** |
| Bird = Det, Pet = Seg | 89.58% (3,105 / 3,466) | 86.64% | 89.43% | — |

### Stage-by-Stage Summary

| Stage | Task & Final Model | Key Result | Log |
|---|---|---|---|
| **Stage 1** | Parent classification — `ConvNeXt-Tiny` (224 px) | **100.00%** T4 val / **99.97%** E2E (`3,465 / 3,466`) | [`01_stage1_classification.log`](logs/01_stage1_classification.log) |
| **Stage 2a** | 4-class segmentation — `UNet++ EffV2-M (640 px) + SegFormer-B2 (512 px)` (`0.55/0.45` MS-TTA) | **94.82%** mIoU (T4) / **94.99%** mIoU (orig-res E2E), `98.55%` pixAcc, `97.42%` mDice | [`02_multiclass_segmentation...txt`](logs/02_multiclass_segmentation_unetpp_effv2m_plus_segformer_b2.txt) |
| **Stage 2b** | Bird detection — `YOLO26x` (768 px, TTA) | **98.97%** mAP@0.5, **93.89%** mAP@0.5:0.95, **94.96%** mean IoU (`3` misses / `2,302`) | [`03_bird_detection_yolo26x.txt`](logs/03_bird_detection_yolo26x.txt) |
| **Stage 3a** | Bird recognition (from scratch, `pretrained=False`) — `ResNet-12` (`crop` 256 px / `seg` 288 px) | Seg: **86.45%** top-1 / **97.09%** top-5 (novel 5w1s `87.97%` / 5w5s `95.45%`); Crop: **84.97%** top-1 / **97.00%** top-5; Open-set: `95.7%–96.3%` ROC-AUC, `9 / 10` anchor test | [`04_bird_crop_resnet12_scratch.txt`](logs/04_bird_crop_resnet12_scratch.txt) |
| **Stage 3b** | Cat & dog breeds — 3-fold `0.45 EVA-02-L (448 px) + 0.55 DINOv2-L (392 px)` (seg) | **98.88%** val restricted (`98.80%` unrestricted; cat `99.13%` / dog `98.78%`, `13` errors / `1,164`); local single-fold `EVA-02-L f0` E2E: `98.71%` (`98.55%` cat / `98.78%` dog) | [`05_catdog_seg_ensemble...txt`](logs/05_catdog_seg_ensemble_eva02_large_dinov2_large.txt) |

Earlier training logs and ablations (including Kaggle TPU v5e-8 experiments) are archived in [`logs/previous_runs/`](logs/previous_runs).

---

### Improvements on this branch

**1. Known birds: second training stage at 320 px.** The same two ResNet-12 models (from scratch, no pretrained weights) continue training at 320 px instead of 224 px (stage 2 in [`04`](notebooks/04_bird_fewshot_recognition.ipynb)). Crop and seg stay separate models. Validation birds, dataset boxes and masks:

| Method | Before | 320 px stage |
|---|---:|---:|
| Crop | 84.88% | **87.23%** |
| Seg | 86.53% | **87.62%** |

`run_tests.py` and notebook 06 use `bird_resnet12_hr_crop_all.pt` / `bird_resnet12_hr_seg_all.pt` if they are in `models/`, otherwise the earlier models. The full pipeline has not been measured with them yet.

**2. Unseen birds: better matching rule.** Within-class whitening plus score normalisation instead of plain cosine similarity, with a "no match" threshold that depends on the gallery size. It is fitted on 127 training species, the threshold on 20 other species. Correct final decisions on the 48 unseen species, gallery of 5 species, dataset boxes and masks (cosine → new rule):

| Method | 1 photo per species | 3 photos | 5 photos | 10 photos |
|---|---:|---:|---:|---:|
| Crop | 77.0% → **78.0%** | 82.1% → **83.2%** | 82.8% → **85.1%** | 84.2% → **86.5%** |
| Seg | 78.3% → **79.6%** | 84.2% → **85.1%** | 85.8% → **86.6%** | 87.0% → **88.4%** |

**Tried, but no gain:** the 320 px stage for the unseen-bird (base) models ([`04c`](notebooks/04c_unseen_bird_high_resolution.ipynb)). 5-way 1-shot went from 86.1% to 85.5% (crop) and from 88.0% to 87.4% (seg), so the earlier base models are still used for unseen birds.

---

## Repository Layout

| Path | Contents |
|---|---|
| [`docs/report_v2.pdf`](docs/report_v2.pdf), [`docs/report_v2.docx`](docs/report_v2.docx) | Final concise 8-page project report (Team `AI_4`) |
| [`notebooks/`](notebooks) | Training, evaluation, and pipeline notebooks (`01`–`07` + `05_catdog_seg_tpu.ipynb`) |
| [`logs/`](logs) | Final Kaggle/local run logs; earlier runs in [`logs/previous_runs/`](logs/previous_runs) |
| [`run_tests.py`](run_tests.py) | Standalone CLI runner for Part 1 (pipeline) and Part 2 (unseen-bird anchor matching) |
| [`download_models.py`](download_models.py) | Downloads all 11 model files (~1.80 GB) from GitHub Release `models-v3` into `models/` |
| [`Dockerfile`](Dockerfile) | GPU inference container packaging `run_tests.py` and `download_models.py` |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |
| [`references.docx`](references.docx) | Academic references for methods used in the project |
| [`assets/`](assets) | `unseen_matcher.pt`, the fitted matching rule for unseen birds |
| [`test/`](test) | Standard folder skeleton (`images/`, `anchor/`, `gallery/`, `outputs/pipeline/`, `outputs/unseen_birds/`) |

### Notebooks

| # | File | Part | Description |
|---|---|---|---|
| 01 | [`01_stage1_classification.ipynb`](notebooks/01_stage1_classification.ipynb) | Part A | `ConvNeXt-Tiny` parent classifier (`bird` / `cat` / `dog`) |
| 02 | [`02_multiclass_segmentation_unetpp_effv2m_plus_segformer_b2.ipynb`](notebooks/02_multiclass_segmentation_unetpp_effv2m_plus_segformer_b2.ipynb) | Part B | `UNet++ EffV2-M + SegFormer-B2` 4-class segmentation ensemble |
| 03 | [`03_bird_detection_yolo26x.ipynb`](notebooks/03_bird_detection_yolo26x.ipynb) | Part C | `YOLO26x` 768 px bird object detector |
| 04 | [`04_bird_fewshot_recognition.ipynb`](notebooks/04_bird_fewshot_recognition.ipynb) | Part D | From-scratch `ResNet-12` bird species recognition (`crop` & `seg`) |
| 05 | [`05_catdog_recognition.ipynb`](notebooks/05_catdog_recognition.ipynb) | Part E | 3-fold `FineGrainedBreedNet` (`EVA-02-L + DINOv2-L`) |
| 05b | [`05_catdog_seg_tpu.ipynb`](notebooks/05_catdog_seg_tpu.ipynb) | Part E (exp.) | Experimental Kaggle TPU v5e-8 (`torch_xla`) training notebook |
| 06 | [`06_full_pipeline.ipynb`](notebooks/06_full_pipeline.ipynb) | Deliverable 3 | Integrated end-to-end test & validation pipeline |
| 07 | [`07_test_unseen_birds.ipynb`](notebooks/07_test_unseen_birds.ipynb) | Deliverable 4 | Open-set unseen-bird anchor matching |

---

## Setup, Models & Usage

### 1. Install Dependencies & Download Weights

```bash
pip install -r requirements.txt
python download_models.py
```

`download_models.py` restores all **11 model files** (~1.80 GB) from GitHub Release `models-v3` into `models/`. The dataset is not committed to Git (`Dataset/`; Kaggle dataset: `minaboktor/cvdatasetfall26`).

> Note: If you have an NVIDIA GPU, install the matching CUDA wheel for `torch==2.6.0` and `torchvision==0.21.0` from [pytorch.org](https://pytorch.org/get-started/locally/). `torch_xla` is only needed on a Kaggle TPU VM for `05_catdog_seg_tpu.ipynb`.

### 2. Run Locally (`run_tests.py`)

Place input files under `test/` (`test/images/` for Part 1; `test/anchor/` and `test/gallery/` for Part 2), then run:

```bash
python run_tests.py --part both
python run_tests.py --part 1 --fast
python run_tests.py --part 2 --threshold 0.38
```

Outputs are saved to `test/outputs/pipeline/` and `test/outputs/unseen_birds/`.

### 3. Run with Docker (GPU)

```bash
docker build -t animal-recognition .
docker run --rm --gpus all \
  -v "${PWD}/models:/app/models:ro" \
  -v "${PWD}/test:/app/test" \
  animal-recognition --part both
```
