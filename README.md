# Fine-grained Animal Recognition

Computer Vision Fall 2026 project. Given an image, the system predicts the parent class (**bird**, **cat**, or **dog**) and then narrows it down to the exact subclass: **195 bird species**, **9 cat breeds**, or **21 dog breeds**. It also includes an open-set matching script that compares an anchor bird image against unseen species not seen during training.

---

## Pipeline Overview

```mermaid
flowchart LR
    A[Input image] --> B[Stage 1<br/>bird / cat / dog<br/>ConvNeXt-Tiny]
    A --> S[Stage 2 Segmentation<br/>bg / bird / cat / dog<br/>SegFormer-B2]
    B -->|bird| D[Stage 2 Detection<br/>YOLO11-s]
    D --> C1[Cropped bird]
    S --> C2[Segmented bird<br/>black background]
    C1 --> F1[Stage 3 Bird Model<br/>SE-ResNet-50 from scratch<br/>Gen 1 + Gen 2]
    C2 --> F2[Stage 3 Bird Model<br/>SE-ResNet-50 from scratch<br/>Gen 1 + Gen 2]
    F1 --> R[Bird species]
    F2 --> R
    B -->|cat / dog| C3[Segmented animal<br/>black background]
    S --> C3
    C3 --> G[Stage 3 Breed Ensemble<br/>3-fold EVA-02-L + DINOv2-L]
    G --> Q[Cat / dog breed]
```

Every run of the integrated test script writes a `<image>.txt` file (line 1: `bird` / `cat` / `dog`, line 2: subclass), the 4-class segmentation mask `<image>_segmentation.png`, and for birds the bounding-box overlay `<image>_detection.jpg`. Sample outputs from every stage are in [`examples/`](examples).

---

## Dataset & Pre-Training Audit

All models share the same stratified **80 / 20 train / validation split** (fixed seed) across **17,264 images** and **225 subclasses**:

| Group | Subclasses | Train | Val | Total |
|---|---:|---:|---:|---:|
| Bird | 195 | 9,129 | 2,302 | 11,431 |
| Cat | 9 | 1,369 | 345 | 1,714 |
| Dog | 21 | 3,300 | 819 | 4,119 |
| **Total** | **225** | **13,798** | **3,466** | **17,264** |

We ran a dataset audit on Kaggle ([`analysis/analysis.ipynb`](analysis/analysis.ipynb), log in [`logs/00b_dataset_audit_multi_backbone_logme_cka.txt`](logs/00b_dataset_audit_multi_backbone_logme_cka.txt), 34.7 min on a T4). A few things that mattered:

- **Integrity:** 0 corrupt images, 8 grayscale (`L`) images, and 939 files with non-1 EXIF orientation tags. Bird bounding boxes and masks agree closely (mean IoU **0.9904**, zero boxes below 0.75).
- **Duplicates / leakage:** 1 exact SHA-256 duplicate group across train/val (0 label conflicts) and 512 near-duplicate pairs (dHash ≤ 6, 153 crossing train/val).
- **Backbone check (LogME / NCM / CKA):** Out of 6 pretrained candidates (`EVA-02-B`, `DINOv2-B`, `ConvNeXt-T`, `ConvNeXt-S`, `Swin-B`, `SigLIP-B`), **EVA-02** ranked highest on both birds (LogME 1.500) and cat/dog breeds (NCM 94.6%), while **DINOv2** was both strong (LogME 1.436, NCM 92.9%) and meaningfully different in feature space (CKA 0.684 vs EVA-02). That directly guided the `EVA-02-Large + DINOv2-Large` pair used for cat/dog recognition.
- **Open-set scoring:** SimpleShot centering + CSLS hubness reduction cut unseen-bird FPR@95TPR from **14.4%** (raw cosine, AUROC 0.9701) down to **8.0%** (AUROC 0.9820).

---

## Results

All numbers below come directly from the saved Kaggle run logs in [`logs/`](logs).

### Stages 1 & 2

| Task | Model | Setup | Validation Result |
|---|---|---|---|
| **Part A:** Stage 1 (bird / cat / dog) | ConvNeXt-Tiny (ImageNet-22k) | 224 px, 5 ep | **99.97%** accuracy (1 error / 3,466) |
| **Part B:** 4-class segmentation | SegFormer-B2 (ADE20K) | 384 px, 15 ep | **94.15% mIoU**, 98.28% pixel acc, 96.97% mean Dice |
| **Part C:** Bird detection | YOLO11-s (COCO) | 512 px, 40 ep (62.4 min) | **99.43% mAP@0.5**, 92.19% mAP@0.5:0.95, mean IoU 94.10% (99.61% ≥ 0.5, 17.2 ms/img) |

Per-class segmentation IoU (with flip TTA): background **97.80%**, bird **92.14%**, cat **93.47%**, dog **93.18%**.

### Stage 3 — Bird Recognition (Part D, trained from scratch)

Both bird models in [`notebooks/04_bird_fewshot_recognition.ipynb`](notebooks/04_bird_fewshot_recognition.ipynb) are trained **strictly from scratch** (`pretrained=False`) on 2× T4 DDP. The architecture is **SE-ResNet-50** with Stage-3/4 GeM + Newton-Schulz iSQRT-COV covariance pooling (`cov_dim=128`), trained using Sub-center ArcFace, episodic prototypical loss, Mutual-Channel Loss (MC-Loss), SnapMix, 4-way rotation supervision, periodic ASAM, progressive resolution (256 → 384 px), Born-Again self-distillation (Gen 1 → Gen 2), and SimpleShot/CSLS evaluation.

| Input | Run (2× T4 DDP) | Gen 1 top-1 (top-5) | Gen 2 top-1 (top-5) | Gen 1 + Gen 2 Ensemble | Log |
|---|---|---:|---:|---:|---|
| Detected crop (`crop`, 6-view TTA) | 120 ep @ 256 px + 40 ep @ 384 px (11.7 h) | 82.23% (95.05%) | 81.71% (95.53%) | **83.10%** (**95.57%**) | [`crop log`](logs/04_bird_crop_seresnet50_scratch_gen1_gen2.txt) |
| Segmented (`seg`, 2-view TTA) | 115 ep @ 256 px + 34 ep @ 384 px (11.9 h) | 85.40% (95.79%) | 85.14% (96.13%) | **85.62%** (**96.35%**) | [`seg log`](logs/04_bird_seg_seresnet50_scratch_gen1_gen2.txt) |

Removing the background helped a lot when training without pretrained weights: the segmented model beats the cropped model by **+2.52 points top-1** (85.62% vs 83.10%). Most remaining errors are very close sibling pairs (e.g. Common Tern vs Arctic Tern, Western Gull vs California Gull, Common Raven vs American Crow).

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

### End-to-End Pipeline & Unseen Bird Matching

End-to-end evaluation of the full pipeline (`06`) and unseen-bird anchor matcher (`07`) using predicted boxes and masks (never ground truth):

- **Integrated pipeline (`06`, 3,466 val images):** Stage 1 **99.97%**, class **and** subclass both right **94.26%** (birds 92.48% det / 90.01% seg / 92.48% fused; cats 96.52%; dogs 98.29%), **269.9 ms/image** on a Kaggle T4.
- **Unseen-bird anchor matching (`07`, 48 held-out species, 2-fold CV threshold `0.3125`):** **88.58%** decision accuracy overall — **95.80%** right species when present, **89.33%** correct "no match" when absent.

---

## Repository Layout

| Path | Contents |
|---|---|
| [`notebooks/`](notebooks) | All training and evaluation notebooks (listed below) |
| [`analysis/`](analysis) | Pre-training dataset audit notebook (`analysis.ipynb`) and `00b_*.png` plots |
| [`logs/`](logs) | Final Kaggle run logs as readable `.txt` files; earlier runs in [`logs/previous_runs/`](logs/previous_runs) |
| [`examples/`](examples) | Sample outputs and plots from every stage (`stage1_classification/`, `stage2_segmentation/`, `stage2_bird_detection/`, `stage3_bird_recognition/`, `stage3_catdog_recognition/`, `pipeline/`, `unseen_birds/`) |
| [`discussion_test.py`](discussion_test.py) | Standalone script matching notebook `08` for running the demo locally |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [`references.docx`](references.docx) | Academic references for the techniques used in Stage 3 |

### Notebooks

| # | File | Part | Main output |
|---|---|---|---|
| 00 | [`00_data_preparation_and_eda.ipynb`](notebooks/00_data_preparation_and_eda.ipynb) | Data checks & 80/20 split | `splits.csv` |
| 01 | [`01_stage1_classification.ipynb`](notebooks/01_stage1_classification.ipynb) | Part A: bird / cat / dog | `stage1_classifier.pt` |
| 02 | [`02_multiclass_segmentation.ipynb`](notebooks/02_multiclass_segmentation.ipynb) | Part B: 4-class segmentation | `segmentation_segformer.pt` |
| 03 | [`03_bird_detection.ipynb`](notebooks/03_bird_detection.ipynb) | Part C: bird detection | `bird_detector_yolo.pt` |
| 04 | [`04_bird_fewshot_recognition.ipynb`](notebooks/04_bird_fewshot_recognition.ipynb) | Part D: bird recognition from scratch (crop + seg) | `bird_fewshot_crop.pt`, `bird_fewshot_seg.pt` |
| 05 | [`05_catdog_recognition.ipynb`](notebooks/05_catdog_recognition.ipynb) | Part E: 3-fold EVA-02-L + DINOv2-L breeds (GPU) | `catdog_*_f{0,1,2}.pt` |
| 05b | [`05_catdog_seg_tpu.ipynb`](notebooks/05_catdog_seg_tpu.ipynb) | Part E: experimental TPU v5e-8 (`torch_xla`) variant | — |
| 06 | [`06_integrated_test_pipeline.ipynb`](notebooks/06_integrated_test_pipeline.ipynb) | Integrated test pipeline | `.txt`, `_segmentation.png`, `_detection.jpg` |
| 07 | [`07_individual_test_unseen_birds.ipynb`](notebooks/07_individual_test_unseen_birds.ipynb) | Unseen-bird anchor matching | match / "no match" |
| 08 | [`08_discussion_test.ipynb`](notebooks/08_discussion_test.ipynb) | Discussion-day demo (06 + 07 locally) | same as 06 + 07 |

---

## Setup & Running Locally

```bash
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install a CUDA-enabled PyTorch build first from [pytorch.org](https://pytorch.org/get-started/locally/). The experimental TPU notebook (`05_catdog_seg_tpu.ipynb`) additionally requires `torch_xla` on a Kaggle TPU VM and is not included in `requirements.txt`.

Data and trained checkpoints are not committed to Git:

- **Dataset** (~1.7 GB): `Dataset/` with `Birds/` (`images/`, `masks/`, `bboxes/`), `Cats/` (`images/`, `masks/`), and `Dogs/` (`images/`, `masks/`). On Kaggle it lives at `minaboktor/cvdatasetfall26`.
- **Checkpoints:** stored in the outputs of the Kaggle notebooks (`minaboktor/04-bird-few-shot-recognition`, `minaboktor/05-catdog-seg-gpu`, `minaboktor/05-catdog-seg-gpu-part-2`, `minaboktor/05-catdog-seg-ensemble`, and the Stage 1–2 notebooks). Place downloaded files in `models/` next to this README.

To run the local discussion demo:

```bash
python discussion_test.py          # runs both pipeline (Part 1) and unseen-bird test (Part 2)
python discussion_test.py --part 1 # integrated pipeline only
python discussion_test.py --part 2 # unseen-bird matching only
```

Input folders (`discussion/test_images/`, `discussion/anchor/`, `discussion/gallery/`) and output folders (`discussion/outputs/`) are created automatically on the first run.
