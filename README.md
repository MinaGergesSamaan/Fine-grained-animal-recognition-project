# Fine-grained Animal Recognition Project

Computer Vision course project (Fall 2026). The system takes an image, recognises whether it shows a **cat, dog or bird**,
then recognises the **fine-grained subclass**: one of 195 bird species, 9 cat breeds or 21 dog breeds.
It also matches **new, unseen bird species** to a reference image with few-shot learning.

> **Status: v2 branch (code ready, training pending).** The results below are still the **v1** results.
> v2: the bird few-shot models are now a ResNet-12 trained **from scratch** (no pretrained weights, own few-shot code),
> as the TA required. Other upgrades: higher resolution (336-512 px), YOLO11-m, layer-wise learning-rate decay, both Kaggle GPUs,
> segmented inputs cropped around the animal, prototype+classifier fusion, stage-1 × segmentation cross-check,
> an ensemble for unseen birds, and Grad-CAM explainability. Details and run plan: [`docs/V2_CHANGES.md`](docs/V2_CHANGES.md).

---

## How the system works

```mermaid
flowchart LR
    A[Input image] --> B[Stage 1<br/>bird / cat / dog<br/>ConvNeXt-Tiny]
    A --> S[Segmentation<br/>background / bird / cat / dog<br/>SegFormer-B2]
    B -->|bird| D[Bird detection<br/>YOLO11-s]
    D --> C1[Crop of the detected bird]
    S --> C2[Segmented bird<br/>black background]
    C1 --> F1[Few-shot model<br/>DINOv2 ViT-B + prototypes]
    C2 --> F2[Few-shot model<br/>DINOv2 ViT-B + prototypes]
    F1 --> R[Bird species<br/>fused prediction]
    F2 --> R
    B -->|cat / dog| C3[Segmented animal<br/>black background]
    S --> C3
    C3 --> G[Breed classifier<br/>DINOv2 ViT-B]
    G --> Q[Cat / dog breed]
```

For every test image the pipeline writes `<image>.txt` (line 1: `cat` / `dog` / `bird`, line 2: subclass),
the segmentation mask `<image>_segmentation.png`, and for birds the detection `<image>_detection.jpg`.
See [`examples/pipeline/`](examples/pipeline).

---

## Results (v1, validation split: 20 % of every subclass, never used for training)

| Part | Model | Result |
|---|---|---|
| A. Stage 1: bird / cat / dog | ConvNeXt-Tiny (ImageNet-22k) | **99.97 %** accuracy (1 error in 3,466 images) |
| B. 4-class segmentation | SegFormer-B2 (ADE20K) | **94.1 % mIoU**, 98.3 % pixel accuracy, 97.0 % mean Dice |
| C. Bird detection | YOLO11-s (COCO) | **99.4 % mAP@0.5**, 92.2 % mAP@0.5:0.95, mean IoU 94.1 % |
| D. Bird species, detected-bird input | DINOv2 ViT-B/14 + prototypical / ArcFace training | **92.4 %** (195-way), top-5 97.9 % |
| D. Bird species, segmented-bird input | same | **90.7 %** (195-way), top-5 97.7 % |
| D. Few-shot on 48 *unseen* bird species | same, trained without these species | 5-way 1-shot **95.8 %**, 5-way 5-shot **98.7 %** |
| E. Cat / dog breeds, original input | DINOv2 ViT-B/14 fine-tuned | **98.3 %** (30 breeds) |
| E. Cat / dog breeds, segmented input | same | **98.0 %** (97.9 % with predicted masks) |

**Full pipeline** (06), using *predicted* boxes and masks on all 3,466 validation images:

| | Accuracy |
|---|---|
| Stage 1 (bird / cat / dog) | 99.97 % |
| Class **and** subclass both correct | **94.3 %** |
| Birds: detection / segmentation / fused | 92.5 % / 90.0 % / 92.5 % |
| Cats / dogs (segmented input) | 96.5 % / 98.3 % |
| Time per image (Kaggle T4) | 0.27 s |

**Unseen-bird matching** (07): anchor vs. 5 images of unseen species, answering the matching species or "no match".
The decision is correct in **88.6 %** of trials: 95.8 % right species when it is present, 89.3 % correct "no match" when absent.
The threshold was calibrated on different unseen species than it was tested on. The hardest case is very similar species,
for example Fox Sparrow vs Song Sparrow ([`examples/unseen_birds/`](examples/unseen_birds)).

All numbers come from [`results/`](results), and the plots are in [`figures/`](figures).

---

## Repository layout

| Path | What is inside |
|---|---|
| [`notebooks/`](notebooks) | the 9 notebooks (run in order, see below) |
| [`discussion_test.py`](discussion_test.py) | same as notebook 08: runs the test pipeline on a laptop for the project discussion |
| [`results/`](results) | metrics of every model (JSON) and the full pipeline's per-image predictions (CSV) |
| [`figures/`](figures) | training curves, confusion matrices, validation visualisations |
| [`logs/`](logs) | Kaggle training logs of notebooks 04-07 |
| [`examples/`](examples) | example pipeline outputs and unseen-bird matching results |
| [`docs/HOW_TO_RUN.md`](docs/HOW_TO_RUN.md) | step-by-step: Kaggle, Colab, local PC, discussion day |
| [`docs/V2_CHANGES.md`](docs/V2_CHANGES.md) | v2 upgrades and the v2 run plan |

### Notebooks

| # | Notebook | Project part | Main output |
|---|---|---|---|
| 00 | `00_data_preparation_and_eda` | data checks, statistics, train/val split | `splits.csv`, figures |
| 01 | `01_stage1_classification` | A: bird / cat / dog | `stage1_classifier.pt` |
| 02 | `02_multiclass_segmentation` | B: 4-class segmentation | `segmentation_segformer.pt` |
| 03 | `03_bird_detection` | C: bird detection | `bird_detector_yolo.pt` |
| 04 | `04_bird_fewshot_recognition` | D: few-shot bird species (detected + segmented input) | `bird_fewshot_*.pt` |
| 05 | `05_catdog_recognition` | E: breeds (original + segmented input) | `catdog_classifier_*.pt` |
| 06 | `06_integrated_test_pipeline` | integrated test script + end-to-end evaluation | txt / detection / mask per image |
| 07 | `07_individual_test_unseen_birds` | individual test: anchor vs N unseen birds | match or "no match" |
| 08 | `08_discussion_test` | 06 + 07 for the discussion day, on a laptop | same |

All notebooks share the **same 80 / 20 train / validation split** (fixed seed), so no model is evaluated on images
another model trained on. 48 bird species are held out of few-shot training to measure generalisation to unseen species.

---

## Data and models (not in this repository)

* **Dataset** (1.7 GB): `Dataset/` with `Birds/`, `Cats/`, `Dogs/`, each containing `images/` and `masks/`, plus `bboxes/`
  for birds. 195 bird species, 9 cat breeds, 21 dog breeds, 17,264 images.
* **Trained models** (about 2.4 GB, too large for GitHub): on Kaggle, in the outputs of the notebooks `vision-1` … `vision-7`.
  Ask Mina for access, or re-train with the notebooks. They go in a `models/` folder next to this README.

## Tech

PyTorch, timm (ConvNeXt, DINOv2), Hugging Face Transformers (SegFormer), Ultralytics (YOLO11). Trained on a Kaggle T4 GPU
with fp16 mixed precision.
