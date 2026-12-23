# Trained models

| File | Made by | What it is |
|---|---|---|
| `01_stage1_classification/stage1_classifier.pt` | `notebooks/01_stage1_classification.ipynb` | ConvNeXt-Tiny, bird / cat / dog |
| `04_bird_resnet12_scratch/bird_resnet12_crop_all.pt` | `notebooks/04_bird_fewshot_recognition_resnet12_scratch.ipynb` | ResNet-12 from scratch, cropped bird, all 195 species |
| `04_bird_resnet12_scratch/bird_resnet12_seg_all.pt` | same | same, segmented bird |
| `04_bird_resnet12_scratch/bird_resnet12_crop_base.pt` | same | cropped bird, trained without the 48 unseen-test species |
| `04_bird_resnet12_scratch/bird_resnet12_seg_base.pt` | same | same, segmented bird |
| `04_bird_resnet12_scratch/bird_resnet12_thresholds.json` | same | "no match" thresholds |

Validation accuracy: stage 1 100 % (3,466 images). Birds, 195 species: crop 84.9 %, segmented 86.5 % (2,302 images).

Notes:
* GitHub only takes files up to 100 MB, so the stage-1 weights are saved in half precision (111 MB -> 56 MB). They load the same
  way, and gave the same answers as the original file on 300 test photos.
* The notebook saves the bird models as `bird_fewshot_*`. They are renamed here because `discussion_test.py` and notebooks 06-08
  look for `bird_fewshot_*` anywhere in the project and expect a different network. They are also not the SE-ResNet-50 models
  from `notebooks/04_bird_fewshot_recognition.ipynb`.
