# Fine-grained Animal Recognition Project

Computer Vision course project (Fall 2026). The system takes an image, recognises whether it shows a **cat, dog or bird**,
then recognises the **fine-grained subclass**: one of 195 bird species, 9 cat breeds or 21 dog breeds.
It also matches **new, unseen bird species** to a reference image with few-shot learning.

> **Status: v2 branch, trained.** The results below are the latest runs (v1 results are on the `main` branch).
> The bird few-shot models are a ResNet-12 trained **from scratch** (no pretrained weights, own few-shot code), as the
> TA required; the bird rows show **v3** of notebook 04 (augmentation, label smoothing, EMA weights, feature centering).
> Other upgrades: higher resolution (336-512 px), YOLO11-m, layer-wise learning-rate decay, segmented inputs cropped
> around the animal, prototype+classifier fusion, stage-1 × segmentation cross-check, and Grad-CAM explainability.
> The pipeline (06) and unseen-bird (07) numbers are still from the v2 bird models; they will be updated after
> 06 and 07 are re-run with the v3 models. Details: [`docs/V2_CHANGES.md`](docs/V2_CHANGES.md).

---

## How the system works

```mermaid
flowchart LR
    A[Input image] --> B[Stage 1<br/>bird / cat / dog<br/>ConvNeXt-Tiny]
    A --> S[Segmentation<br/>background / bird / cat / dog<br/>SegFormer-B2]
    B -->|bird| D[Bird detection<br/>YOLO11-m]
    D --> C1[Crop of the detected bird]
    S --> C2[Segmented bird<br/>black background]
    C1 --> F1[Few-shot model<br/>ResNet-12 from scratch + prototypes]
    C2 --> F2[Few-shot model<br/>ResNet-12 from scratch + prototypes]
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

## Results (validation split: 20 % of every subclass, never used for training)

| Req. | Part | Model | Result |
|---|---|---|---|
| a | Stage 1: bird / cat / dog | ConvNeXt-Tiny (ImageNet-22k) | **100 %** accuracy (3,466 / 3,466 images) |
| c | 4-class segmentation | SegFormer-B2 (ADE20K), 512 px | **94.4 % mIoU**, 98.4 % pixel accuracy, 97.1 % mean Dice |
| b | Bird detection | YOLO11-m (COCO), 640 px | **98.9 % mAP@0.5**, 92.1 % mAP@0.5:0.95, mean IoU of top box 94.1 % |
| d | Bird species, detected-bird input | ResNet-12 **from scratch** + prototypical / cosine-margin training (v3) | **83.1 %** (195-way), top-5 95.7 %; same with YOLO boxes |
| e | Bird species, segmented-bird input | same | **84.8 %** (195-way), top-5 96.4 %; same with SegFormer masks |
| d+e | Bird species, both inputs fused | same | **86.1 %** (predicted boxes and masks) |
| d, e | Few-shot on 48 *unseen* bird species | same, trained without these species | crop: 5-way 1-shot **81.5 %**, 5-shot **92.8 %**; seg: 1-shot **82.2 %**, 5-shot **93.3 %** |
| f | Cat / dog breeds, original input | DINOv2 ViT-B/14 fine-tuned, 336 px | **98.8 %** (30 breeds) |
| g | Cat / dog breeds, segmented input | same | **98.4 %** (same with predicted masks) |

Bird models, v2 → v3 (same from-scratch network, v3 adds regularisation against overfitting):

| | v2 | v3 |
|---|---|---|
| Crop input, 195-way | 80.2 % | **83.1 %** |
| Segmented input, 195-way | 83.1 % | **84.8 %** |
| Both fused | 84.6 % | **86.1 %** |
| Unseen species, 5-way 1-shot (crop / seg) | 76.1 / 79.7 % | **81.5 / 82.2 %** |
| Unseen species, 5-way 5-shot (crop / seg) | 89.4 / 91.6 % | **92.8 / 93.3 %** |

A second, seg-only v3 run reached 85.1 % (195-way) and 82.3 % (1-shot), so run-to-run variation is about ±0.5 points.
For comparison, v1 used a pretrained DINOv2 for birds: 92.4 % (crop) / 90.7 % (seg); the TA requires from-scratch training.

**Full pipeline** (06, requirement h1, with the v2 bird models), using *predicted* boxes and masks on all 3,466 validation images:

| | Accuracy |
|---|---|
| Stage 1 (bird / cat / dog) | 100 % |
| Class **and** subclass both correct | **89.1 %** |
| Birds: detection / segmentation / fused | 80.1 % / 82.6 % / 84.4 % |
| Cats / dogs (end to end) | 98.0 % / 98.5 % |
| Cat/dog breeds: original / segmented / both fused | 98.8 % / 98.4 % / 98.5 % |
| Time per image (Kaggle T4) | 0.27 s |

**Unseen-bird matching** (07, requirement h2, with the v2 bird models): anchor vs. 5 images of unseen species, answering the matching species or "no match".
The decision is correct in **71.9 %** of trials: 83.0 % right species when it is present, 80.6 % correct "no match" when absent
(5-way 1-shot 83.4 %, 5-shot 93.8 % with crop + seg fused). The threshold (0.355) was calibrated on different unseen
species than it was tested on. The hardest case is very similar species, for example Fox Sparrow vs Song Sparrow
([`examples/unseen_birds/`](examples/unseen_birds)).

All numbers come from [`results/`](results) and the logs in [`logs/`](logs); the plots (training curves, confusion matrices, Grad-CAM heatmaps, validation examples) are in [`figures/`](figures). Example outputs of the two test scripts are in [`examples/`](examples).

---

## Repository layout

| Path | What is inside |
|---|---|
| [`notebooks/`](notebooks) | the 9 notebooks (run in order, see below) |
| [`discussion_test.py`](discussion_test.py) | same as notebook 08: runs the test pipeline on a laptop for the project discussion |
| [`results/`](results) | metrics of every model (JSON), the full pipeline's per-image predictions and YOLO's per-epoch metrics (CSV) |
| [`figures/`](figures) | training curves, confusion matrices, Grad-CAM heatmaps, validation visualisations |
| [`logs/`](logs) | Kaggle logs of notebooks 01-07 as plain text (04: v3 run; the v2 run and a seg-only v3 re-run are kept too) |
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
