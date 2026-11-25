# How to run

## 1. Training on Kaggle (recommended: free T4 GPU, 30 h/week)

1. Upload the `Dataset` folder as a **Kaggle Dataset** (Datasets → New Dataset).
2. For each notebook: **Create → New Notebook → File → Import Notebook**, then in the right panel:
   * **Accelerator: GPU T4 x2** (notebook 00 only: **None**), **Internet: On** (needed to download pretrained weights;
     your account must be phone-verified),
   * **Add Input** → your dataset.
3. **Save Version → Save & Run All (Commit)**, then stop the editor session (power button). The commit runs in the
   background and saves the notebook **with its training logs**, plus `models/`, `results/`, `figures/`.
4. Order: 01, 02, 03 and 05 are independent (max 2 GPU runs at a time). 04 after 02 and 03; 06 and 07 at the end.
5. Notebooks that need earlier models: **Add Input → Notebooks → Your Work** → add the outputs of earlier notebooks.
   The code finds the model files automatically.

   | Notebook | Inputs besides the dataset |
   |---|---|
   | 04 | outputs of 02, 03 (optional: used for the predicted-box / predicted-mask evaluation) |
   | 05 | output of 02 (optional, same reason) |
   | 06 | outputs of 01, 02, 03, 04, 05 |
   | 07 | outputs of 02, 03, 04 |

**Kaggle tips**
* *Stuck on "Queued"*: stop all interactive sessions (Active Events). Open the notebook editor with GPU, run `!nvidia-smi`:
  if a Tesla T4 table appears, delete that cell and commit. If not, Kaggle has no free GPU: try later (nights are easier).
* A large **dataset you uploaded yourself** can block runs while Kaggle is still preparing it. Attach notebook outputs instead.
* **Downloading large outputs:** the browser download often fails. Use the Kaggle CLI instead:
  ```
  pip install -U kaggle
  kaggle auth login
  kaggle kernels output <kaggle-user>/<notebook-name> -p "<destination folder>"
  ```

## 2. Google Colab (alternative)

Put the project folder in Google Drive as `MyDrive/Vision project`, with `Dataset.zip` inside (it is unzipped
to the fast local disk automatically). Runtime → **T4 GPU** → Run all. Outputs go to `MyDrive/Vision project/outputs/`.

## 3. Local PC (inference / discussion)

```
pip install -r requirements.txt
```
With an NVIDIA GPU, first install PyTorch with CUDA from https://pytorch.org (otherwise it runs on CPU, about 1-3 s per image).
Put the 11 trained files in `models/` (next to this repository's README):

`stage1_classifier.pt`, `segmentation_segformer.pt`, `bird_detector_yolo.pt`, `bird_fewshot_crop_all.pt`,
`bird_fewshot_seg_all.pt`, `bird_fewshot_crop_base.pt`, `bird_fewshot_seg_base.pt`, `bird_fewshot_thresholds.json`,
`catdog_classifier_seg.pt`, `catdog_classifier_orig.pt`, `unseen_matcher.json`

## 4. Discussion day (notebook 08 / `discussion_test.py`)

Folders (created automatically on the first run):

| Folder | Put here |
|---|---|
| `discussion/test_images/` | the TA's images (cat / dog / bird), for the integrated pipeline |
| `discussion/anchor/` | the anchor (reference) bird image, for the unseen-bird test |
| `discussion/gallery/` | the N unseen-bird images (flat, or one sub-folder per species) |

Run **either**:
* VS Code: open `notebooks/08_discussion_test.ipynb` → select the Python kernel → **Run All**, or
* terminal: `python discussion_test.py` (`--part 1` = pipeline only, `--part 2` = unseen birds only).

Results go to `discussion/outputs/pipeline/` (one `.txt`, `_detection.jpg`, `_segmentation.png` per image, plus
`predictions.csv` and `summary.png`) and `discussion/outputs/unseen_birds/` (`<anchor>_result.txt` and `.png`).
No internet is needed.
