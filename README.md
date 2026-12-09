# Fine-grained Animal Recognition Project

Computer Vision course project (Fall 2026). The system takes an image, recognises whether it shows a **cat, dog or bird**,
then recognises the **fine-grained subclass**: one of 195 bird species, 9 cat breeds or 21 dog breeds.
It also matches **new, unseen bird species** to a reference image with few-shot learning.

> **Status: v2 branch, trained.** The results below are the **v2** runs (v1 results are on the `main` branch).
> v2: the bird few-shot models are a ResNet-12 trained **from scratch** (no pretrained weights, own few-shot code),
> as the TA required. Other upgrades: higher resolution (336-512 px), YOLO11-m, layer-wise learning-rate decay,
> segmented inputs cropped around the animal, prototype+classifier fusion, stage-1 × segmentation cross-check,
> and Grad-CAM explainability. A v3 of notebook 04 (less overfitting) is being trained now; its numbers will replace
> the bird rows below. Details: [`docs/V2_CHANGES.md`](docs/V2_CHANGES.md).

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

## Results (v2, validation split: 20 % of every subclass, never used for training)

| Req. | Part | Model | Result |
|---|---|---|---|
| a | Stage 1: bird / cat / dog | ConvNeXt-Tiny (ImageNet-22k) | **100 %** accuracy (3,466 / 3,466 images) |
| c | 4-class segmentation | SegFormer-B2 (ADE20K), 512 px | **94.4 % mIoU**, 98.4 % pixel accuracy, 97.1 % mean Dice |
| b | Bird detection | YOLO11-m (COCO), 640 px | **98.9 % mAP@0.5**, 92.1 % mAP@0.5:0.95, mean IoU of top box 94.1 % |
| d | Bird species, detected-bird input | ResNet-12 **from scratch** + prototypical / cosine-margin training | **80.2 %** (195-way), top-5 94.5 %; 80.1 % with YOLO boxes |
| e | Bird species, segmented-bird input | same | **83.1 %** (195-way), top-5 95.4 %; 82.5 % with SegFormer masks |
| d+e | Bird species, both inputs fused | same | **84.6 %** (predicted boxes and masks) |
| d, e | Few-shot on 48 *unseen* bird species | same, trained without these species | crop: 5-way 1-shot **76.1 %**, 5-shot **89.4 %**; seg: 1-shot **79.7 %**, 5-shot **91.6 %** |
| f | Cat / dog breeds, original input | DINOv2 ViT-B/14 fine-tuned, 336 px | **98.8 %** (30 breeds) |
| g | Cat / dog breeds, segmented input | same | **98.4 %** (same with predicted masks) |

The from-scratch bird models overfit (about 99 % on training images vs 80-83 % on validation); the v3 run of notebook 04
adds stronger augmentation, label smoothing, EMA weights and feature centering to close that gap.
For comparison, v1 used a pretrained DINOv2 for birds: 92.4 % (crop) / 90.7 % (seg).

**Full pipeline** (06, requirement h1), using *predicted* boxes and masks on all 3,466 validation images:

| | Accuracy |
|---|---|
| Stage 1 (bird / cat / dog) | 100 % |
| Class **and** subclass both correct | **89.1 %** |
| Birds: detection / segmentation / fused | 80.1 % / 82.6 % / 84.4 % |
| Cats / dogs (end to end) | 98.0 % / 98.5 % |
| Cat/dog breeds: original / segmented / both fused | 98.8 % / 98.4 % / 98.5 % |
| Time per image (Kaggle T4) | 0.27 s |

**Unseen-bird matching** (07, requirement h2): anchor vs. 5 images of unseen species, answering the matching species or "no match".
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
| [`logs/`](logs) | Kaggle logs of notebooks 01-07 (v2 runs, plain text) |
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
