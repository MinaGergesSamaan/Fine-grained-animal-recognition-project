# Fine-grained Animal Recognition

Computer Vision Fall 2026 project. Given an image, the system predicts the parent class (**bird**, **cat**, or **dog**) and then narrows it down to the exact subclass: **195 bird species**, **9 cat breeds**, or **21 dog breeds**. It also includes an open-set matching script that compares an anchor bird image against unseen species not seen during training.

---

## Pipeline Overview

```mermaid
flowchart LR
    A[Input image] --> B[Stage 1<br/>bird / cat / dog<br/>ConvNeXt-Tiny]
    A --> S[Stage 2 Segmentation<br/>bg / bird / cat / dog<br/>UNet++ EffNetV2-M + SegFormer-B2]
    B -->|bird| D[Stage 2 Detection<br/>YOLO26x]
    D --> C1[Cropped bird]
    S --> C2[Segmented bird<br/>black background]
    C1 --> F1[Stage 3 method 1<br/>ResNet-12 from scratch]
    C2 --> F2[Stage 3 method 2<br/>ResNet-12 from scratch]
    F1 --> R1[Species from the crop]
    F2 --> R2[Species from the segmentation]
    B -->|cat / dog| C3[Segmented animal<br/>black background]
    S --> C3
    C3 --> G[Stage 3 breeds<br/>EVA-02-L]
    G --> Q[Cat / dog breed]
```

The two bird methods are **separate**: one only sees the detected crop, the other only the segmented bird. Their results are never combined.

Every run of the integrated test script writes a `<image>.txt` file (line 1: `bird` / `cat` / `dog`, line 2: subclass), the 4-class segmentation mask `<image>_segmentation.png`, and for birds the bounding-box overlay `<image>_detection.jpg`. Sample outputs from every stage are in [`examples/`](examples).

---

## Dataset

All models share the same stratified **80 / 20 train / validation split** (fixed seed) across **17,264 images** and **225 subclasses**:

| Group | Subclasses | Train | Val | Total |
|---|---:|---:|---:|---:|
| Bird | 195 | 9,129 | 2,302 | 11,431 |
| Cat | 9 | 1,369 | 345 | 1,714 |
| Dog | 21 | 3,300 | 819 | 4,119 |
| **Total** | **225** | **13,798** | **3,466** | **17,264** |

---

## Results

The numbers below come from the saved run logs in [`logs/`](logs), except the unseen-bird table (see its note).

### Stages 1 & 2

| Task | Model | Validation result | Log |
|---|---|---|---|
| **Part A:** Stage 1 (bird / cat / dog) | ConvNeXt-Tiny (ImageNet-22k), 224 px | **99.97%** in the full pipeline (1 error / 3,466) | [`01`](logs/01_stage1_classification.log) |
| **Part B:** 4-class segmentation | UNet++ (EfficientNetV2-M) + SegFormer-B2, 512 + 640 px | **94.99% mIoU**, 98.55% pixel accuracy, 97.42% mean Dice | [`02`](logs/02_multiclass_segmentation_unetpp_effv2m_plus_segformer_b2.txt) |
| **Part C:** Bird detection | YOLO26x, 768 px | **98.97% mAP@0.5**, 93.89% mAP@0.5:0.95, mean IoU 94.96% (99.65% ≥ 0.5) | [`03`](logs/03_bird_detection_yolo26x.txt) |

### Stage 3 — Bird Recognition (Part D, trained from scratch)

[`notebooks/04_bird_fewshot_recognition.ipynb`](notebooks/04_bird_fewshot_recognition.ipynb) trains two **ResNet-12** few-shot models **from random weights** (no pretrained weights, the few-shot method is our own code): 16-way episodes with a prototypical loss, a cosine classifier with a margin, a self-supervised rotation task, DropBlock, background swap, an EMA copy of the weights and self-distillation from our own earlier from-scratch model.

| Method | Top-1 (195 species) | Top-5 | Log |
|---|---:|---:|---|
| Detected crop | **84.97%** | 97.00% | [`crop`](logs/04_bird_crop_resnet12_scratch.txt) |
| Segmented bird | **86.45%** | 97.09% | [`seg`](logs/04_bird_seg_resnet12_scratch.txt) |

Measured in the full pipeline with predicted boxes and masks. An SE-ResNet-50 trained from scratch was also tried (83.10% / 85.62%, logs in [`logs/previous_runs/`](logs/previous_runs)). Most remaining errors are lookalike species (e.g. Common Tern vs Arctic Tern).

### Stage 3 — Cat & Dog Breed Recognition (Part E)

For the 30 breeds (9 cat, 21 dog; 4,669 train across 3 stratified folds, 1,164 held-out val), [`notebooks/05_catdog_recognition.ipynb`](notebooks/05_catdog_recognition.ipynb) trains two complementary ViT-Large backbones with multi-layer token fusion (FFVT), gated spatial attention pooling, Sub-center ArcFace, 2 LP + 10 FT epochs with layer-wise LR decay, Mixup/CutMix, periodic ASAM, model soup, temperature scaling, 6-view TTA, and species-restricted decoding.

**Segmented input (final ensemble):**

| Model / Blend | Resolution | 3-Fold OOF | Held-out Val (unrest.) | Held-out Val (restricted) | Cat / Dog | Time |
|---|---:|---:|---:|---:|---:|---:|
| `eva02_large_patch14_448` | 448 px | 98.29% | 98.45% | 98.45% | 97.97% / 98.66% | 9.9 h |
| `vit_large_patch14_reg4_dinov2` | 392 px | 97.39% | 98.54% | 98.63% | 98.84% / 98.53% | 6.5 h |
| **Blend: 0.45 EVA-02-L + 0.55 DINOv2-L** | — | 98.09% (NLL 0.07895) | **98.80%** | **98.88%** (NLL 0.05704) | **99.13% / 98.78%** | — |

The final segmented ensemble gets **1,151 / 1,164** validation images right (**13 errors total**). For reference, few-shot evaluation on the same segmented features reached 95.62% (frozen 5-shot), 95.96% (frozen all-shot), and 98.63% (fine-tuned prototypes).

**Original input (for comparison):**

| Model | 3-Fold OOF | Held-out Val (restricted) | Cat / Dog | Notes |
|---|---:|---:|---:|---|
| `eva02_large_patch14_448` | 98.33% | **98.63%** | 98.26% / 98.78% | 3/3 folds complete |
| `vit_large_patch14_reg4_dinov2` | 97.60% | **98.54%** | 98.55% / 98.53% | 3/3 folds complete |
| `convnext_large_mlp` (384 px) | 97.30% (fold 0) | — | — | Stopped after fold 0 FT ep 10 (kernel died) |

### End-to-End Pipeline

[`06`](logs/06_full_pipeline_end_to_end_rtx3050.txt), 3,466 validation images, predicted boxes and masks only, 930 ms/image on a laptop RTX 3050 (4 GB). The pipeline uses one breed model (EVA-02-L, fold 0), not the six-model ensemble above.

| | Birds | Cats | Dogs | Class and subclass both right |
|---|---:|---:|---:|---:|
| Bird method: segmentation | 86.45% | 98.55% | 98.78% | **90.57%** |
| Bird method: detected crop | 84.97% | 98.55% | 98.78% | **89.58%** |

### Unseen Birds (anchor vs. gallery)

The **base** bird models never saw 48 of the species, and all numbers below are on those 48. Plain cosine similarity was replaced by our own matching rule: within-class whitening plus score normalisation, with a "no match" threshold that depends on the gallery size. The rule was fitted on 127 training species and its threshold on 20 other species. The table uses the dataset's boxes and masks.

| | 1 photo per species | 3 photos | 5 photos | 10 photos |
|---|---:|---:|---:|---:|
| Detected crop, gallery of 5 species | 78.0% | 83.2% | 85.1% | 86.5% |
| Segmented bird, gallery of 5 species | 79.6% | 85.1% | 86.6% | 88.4% |

The table shows how often the final decision (right species or "no match") is correct. With 5 photos per species, plain cosine similarity gave 82.8% (crop) and 85.8% (seg). 5-way accuracy: 1-shot 87.5% / 89.0%, 5-shot 94.8% / 95.8% (crop / seg).

---

## Repository Layout

| Path | Contents |
|---|---|
| [`notebooks/`](notebooks) | All training and evaluation notebooks (listed below) |
| [`logs/`](logs) | Final Kaggle run logs as readable `.txt` files; earlier runs in [`logs/previous_runs/`](logs/previous_runs) |
| [`examples/`](examples) | Sample outputs and plots from every stage |
| [`run_tests.py`](run_tests.py) | Test script: part 1 = full pipeline, part 2 = unseen birds |
| [`download_models.py`](download_models.py) | Downloads the trained models into `models/` |
| [`assets/`](assets) | `unseen_matcher.pt`, the fitted matching rule for unseen birds |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [`references.docx`](references.docx) | Academic references |

### Notebooks

| # | File | Part | Main output |
|---|---|---|---|
| 01 | [`01_stage1_classification.ipynb`](notebooks/01_stage1_classification.ipynb) | Part A: bird / cat / dog | `stage1_classifier.pt` |
| 02 | [`02_multiclass_segmentation_unetpp_effv2m_plus_segformer_b2.ipynb`](notebooks/02_multiclass_segmentation_unetpp_effv2m_plus_segformer_b2.ipynb) | Part B: 4-class segmentation | `segmentation_unetpp_effv2m.pt` |
| 03 | [`03_bird_detection_yolo26x.ipynb`](notebooks/03_bird_detection_yolo26x.ipynb) | Part C: bird detection | `bird_detector_yolo.pt` |
| 04 | [`04_bird_fewshot_recognition.ipynb`](notebooks/04_bird_fewshot_recognition.ipynb) | Part D: bird recognition from scratch (crop, seg) | `bird_resnet12_{crop,seg}_{all,base}.pt` |
| 05 | [`05_catdog_recognition.ipynb`](notebooks/05_catdog_recognition.ipynb) | Part E: cat / dog breeds (GPU) | `catdog_*.pt` |
| 05b | [`05_catdog_seg_tpu.ipynb`](notebooks/05_catdog_seg_tpu.ipynb) | Part E: experimental TPU variant | — |
| 06 | [`06_full_pipeline.ipynb`](notebooks/06_full_pipeline.ipynb) | Integrated test pipeline | `.txt`, segmentation mask, detection image |
| 07 | [`07_test_unseen_birds.ipynb`](notebooks/07_test_unseen_birds.ipynb) | Unseen-bird anchor matching | match / "no match" |

---

## Setup & Running Locally

```bash
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install a CUDA-enabled PyTorch build first from [pytorch.org](https://pytorch.org/get-started/locally/). The experimental TPU notebook (`05_catdog_seg_tpu.ipynb`) additionally requires `torch_xla` on a Kaggle TPU VM and is not included in `requirements.txt`.

Data and trained checkpoints are not committed to Git:

- **Dataset** (~1.7 GB): `Dataset/` with `Birds/` (`images/`, `masks/`, `bboxes/`), `Cats/` (`images/`, `masks/`), and `Dogs/` (`images/`, `masks/`). On Kaggle it lives at `minaboktor/cvdatasetfall26`.
- **Models** (~1.8 GB): `python download_models.py` downloads them from the GitHub release into `models/`.

To run the tests:

```bash
python run_tests.py            # part 1 (pipeline) and part 2 (unseen birds)
python run_tests.py --part 1   # integrated pipeline only
python run_tests.py --part 2   # unseen-bird matching only
python run_tests.py --fast     # faster, slightly less accurate
```

Put the photos in `test/images/` (part 1), `test/anchor/` and `test/gallery/<species>/` (part 2). Results are written to `test/outputs/`.
