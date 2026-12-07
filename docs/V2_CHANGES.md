# v2: what changed and how to run it

## Upgrades

| Notebook | v1 | v2 | Why |
|---|---|---|---|
| 01 Stage 1 | ConvNeXt-T, 224 | same model + **Grad-CAM** | already 99.97 %; Grad-CAM shows the model looks at the animal |
| 02 Segmentation | SegFormer-B2, 384 px, 15 epochs | **512 px**, 16 epochs, **Seg-Grad-CAM** (single GPU: recent `transformers` SegFormer breaks under DataParallel) | finer masks, especially at the edges of small birds |
| 03 Detection | YOLO11-s, 512 px, 40 epochs | **YOLO11-m, 640 px**, 50 epochs | tighter boxes (better localisation) feed better crops to the bird model |
| 04 Bird few-shot | DINOv2 ViT-B (pretrained), 224 px | **ResNet-12 written from scratch, random init (TA requirement)**; v3 after the first from-scratch run overfit (~99 % train vs ~80 % val): 224 px, RandAugment (crop input) + random erasing, label smoothing, EMA weights, feature centering, 100 epochs; prototypical episodes + cosine-margin classifier; segmented bird cropped around its mask; Grad-CAM | TA asked for a from-scratch few-shot model for both inputs |
| 05 Cat/dog | 224 px, 10 epochs, full-frame segmented input | **336 px**, 15 epochs, layer-wise LR decay, **cropped segmented input**, **Grad-CAM** | higher resolution, animal fills the frame |
| 06 Pipeline | | **stage-1 × segmentation cross-check** (if the classifier is unsure, the animal covering most mask pixels decides), score fusion, cat/dog **original+segmented fused** accuracy reported | model integration |
| 07 Unseen birds | fine-tuned DINOv2 vs pretrained | uses the from-scratch few-shot models; the pretrained comparison is **off** by default (TA rule), available only as an optional experiment | keeps the whole few-shot part from scratch |
| 08 Discussion | | supports every option above; works with v1 **and** v2 model files (each model file records which input it was trained on) | safe on discussion day |

Unchanged on purpose: the train/validation split (results stay comparable with v1), the 48 held-out bird species, the output formats.

## Run plan on Kaggle (≈ 15-17 GPU hours in total)

Use **Accelerator: GPU T4** (or T4 x2: everything trains on one GPU, because two-GPU DataParallel crashed
on Kaggle's PyTorch 2.11 / CUDA 13) and **Internet: On**.
Update each existing Kaggle notebook with **File → Import Notebook** (Kaggle keeps the v1 runs as older versions).

| Step | Notebook | Inputs besides the dataset | Approx. time |
|---|---|---|---|
| 1 | 02 segmentation | none | 4-5 h |
| 1 | 03 detection (in parallel) | none | 2.5-3 h |
| 2 | 04 bird few-shot (from scratch, v3): **two copies in parallel**, one with `EXPERIMENTS = ["crop"]`, one with `["seg"]` | none needed (02's model downloads automatically; add 03's output for the predicted-box test) | ~6-7 h each |
| 3 | 05 cat/dog | output of 02 | 2-2.5 h |
| 3 | 01 stage 1 (optional: only adds Grad-CAM) | none | 15 min |
| 4 | 06 pipeline | outputs of 01, 02, 03, 04 (both copies), 05 | 20-30 min |
| 4 | 07 unseen birds | outputs of 02, 03, 04 (both copies) | 40-60 min |

If 04 runs as two copies, each saves its own `bird_fewshot_thresholds.json`. That doesn't matter: notebook 07
re-calibrates the threshold and saves `unseen_matcher.json`, which is what the discussion script uses.

## After the runs

1. Back up the v1 models: rename `models\` to `models_v1\`, and create a new empty `models\`.
2. Download the outputs (`kaggle kernels output ...`) and copy the new model files into `models\`.
3. Run notebook 08 / `discussion_test.py` once as a check.
