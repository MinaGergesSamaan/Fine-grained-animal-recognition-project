"""Standalone CLI test runner matching notebooks 06 & 07.

Engineered for BOTH small batches and thousands of images on local GPUs
(tuned for RTX 3050 4 GB VRAM):
- Path-based low-RAM streaming (never preloads all decoded images or raw masks)
- Lossless PNG-byte compression for inter-stage masks (~2 KB/mask)
- Multi-threaded image loading via ThreadPoolExecutor
- Higher tuned batch sizes + automatic CUDA OOM backoff
- Live flushed progress, ETA, and peak VRAM reporting per stage
- Strictly separate parallel bird methods (detection vs segmentation; NO ensembling)

Usage:
  python run_tests.py                         # auto-uses Vision_data_thrus/ when present
  python run_tests.py --data-dir Vision_data_thrus
  python run_tests.py --part 1                # integrated pipeline only
  python run_tests.py --part 2                # individual anchor sets / unseen birds
  python run_tests.py --part 2 --individual-dir Vision_data_thrus/IndividualTest
  python run_tests.py --fast                  # faster single-scale 512px seg + 2-view cat/dog TTA
  python run_tests.py --part 2 --threshold 0.38
  python run_tests.py --no-eval               # skip GT accuracy evaluation in Part 1
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
import math
import os
import random
import re
import sys
import time
import urllib.request
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
for _lg in ("ultralytics", "transformers", "timm", "huggingface_hub"):
    logging.getLogger(_lg).setLevel(logging.ERROR)

import cv2
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFile, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

ImageFile.LOAD_TRUNCATED_IMAGES = True
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ==========================================================================
# Constants matching notebooks 01-05
# ==========================================================================
SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP_SUBDIRS = {"masks", "mask", "bboxes", "bbox", "labels", "annotations"}
GROUP_TO_SPECIES = {
    "birds": "bird", "bird": "bird",
    "cats": "cat", "cat": "cat",
    "dogs": "dog", "dog": "dog",
}
SPECIES_TO_SEG_ID = {"bird": 1, "cat": 2, "dog": 3}
SPECIES = ["bird", "cat", "dog"]
SEG_CLASSES = ["background", "bird", "cat", "dog"]
SEG_COLORS = np.array([[0, 0, 0], [230, 60, 60], [60, 200, 80], [60, 120, 240]], dtype=np.uint8)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SEG_CROP_MARGIN = 0.10
SEG_ENSEMBLE_WEIGHTS = (0.55, 0.45)  # (UNet++ EffV2-M, SegFormer-B2)
SEGFORMER_RELEASE_URL = (
    "https://github.com/MinaGergesSamaan/Fine-grained-animal-recognition-project"
    "/releases/download/models-v2/segmentation_segformer.pt"
)
CATDOG_DEFAULT_VIEWS = (
    (1.0, False), (1.0, True),
    (0.88, False), (0.88, True),
    (0.78, False), (0.78, True),
)
CATDOG_FAST_VIEWS = ((1.0, False), (1.0, True))
CATDOG_TAG_WEIGHTS = {"eva02_large": 0.45, "dinov2_large": 0.55}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
LOW_VRAM = (
    USE_AMP and torch.cuda.get_device_properties(0).total_memory <= 6.5 * (1024 ** 3)
)
VERBOSE = False


def log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu(*objs):
    """Delete references (if passed), collect garbage, and clear CUDA cache."""
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def peak_vram_mb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def reset_peak_vram():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def fmt_eta(elapsed_s, done, total):
    if done <= 0 or done >= total:
        return "0s"
    rem = elapsed_s * (total - done) / done
    if rem >= 60:
        return f"{rem / 60:.1f}m"
    return f"{rem:.0f}s"


def _is_oom_error(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def run_with_oom_backoff(fn, start_batch_size, label="stage"):
    """Run fn(batch_size), halving batch_size automatically on CUDA OOM."""
    bs = max(1, int(start_batch_size))
    while True:
        try:
            return fn(bs)
        except Exception as e:
            if not _is_oom_error(e) or bs <= 1:
                raise
            next_bs = max(1, bs // 2)
            log(f"  [{label}] CUDA OOM at batch_size={bs} -> clearing cache and retrying with batch_size={next_bs}", flush=True)
            free_gpu()
            bs = next_bs


# ==========================================================================
# Image & Compression Helpers (exact match to notebooks 01-05)
# ==========================================================================
def load_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def load_rgb_batch(paths, workers=4):
    if workers <= 1 or len(paths) <= 2:
        return [load_rgb(p) for p in paths]
    with ThreadPoolExecutor(max_workers=min(workers, len(paths))) as ex:
        return list(ex.map(load_rgb, paths))


def encode_mask_png(class_map):
    """Lossless PNG-byte compression (~2 KB/mask) for low RAM on thousands of images."""
    ok, buf = cv2.imencode(".png", class_map)
    if not ok:
        raise RuntimeError("Failed to PNG-encode predicted segmentation mask")
    return buf.tobytes()


def decode_mask_png(buf):
    arr = np.frombuffer(buf, dtype=np.uint8)
    cm = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if cm is None:
        raise RuntimeError("Failed to decode predicted segmentation mask")
    return cm


def encode_pil_png(img):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to PNG-encode cropped image")
    return buf.tobytes()


def decode_pil_png(buf):
    arr = np.frombuffer(buf, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode cropped image")
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def natural_sort_key(val):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(val))]


def list_images(folder):
    p = Path(folder)
    if not p.is_dir():
        return []
    out = []
    for f in p.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
            continue
        rel_dirs = f.relative_to(p).parts[:-1]
        if any(d.lower() in SKIP_SUBDIRS for d in rel_dirs):
            continue
        out.append(f)
    out.sort(key=lambda f: natural_sort_key(f.relative_to(p)))
    return out


def _dir_map(parent):
    parent = Path(parent)
    return {p.name.lower(): p for p in parent.iterdir() if p.is_dir()} if parent.exists() else {}


def _file_map(folder):
    return {p.stem.lower(): p for p in Path(folder).iterdir() if p.is_file()} if folder else {}


def load_mask(path, size):
    """Binary foreground mask (H, W) bool resized to size=(W, H) if needed."""
    with Image.open(path) as m:
        m = m.convert("L")
        if m.size != tuple(size):
            m = m.resize(tuple(size), Image.NEAREST)
        return np.array(m) > 127


def read_bbox(path):
    with open(path, encoding="utf-8") as f:
        vals = f.read().strip().split()
    return [float(v) for v in vals[:4]] if len(vals) >= 4 else None


def metrics_from_cm(cm):
    cm_f = cm.astype(np.float64)
    present = cm_f.sum(1) > 0
    tp = np.diag(cm_f)
    fp = cm_f.sum(0) - tp
    fn = cm_f.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1.0)
    dice = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0)
    return {
        "pixel_acc": float(tp.sum() / np.maximum(cm_f.sum(), 1.0)),
        "mIoU": float(iou[present].mean()) if present.any() else 0.0,
        "mDice": float(dice[present].mean()) if present.any() else 0.0,
        "IoU": {SEG_CLASSES[i]: float(iou[i]) for i in range(len(SEG_CLASSES)) if present[i]},
        "Dice": {SEG_CLASSES[i]: float(dice[i]) for i in range(len(SEG_CLASSES)) if present[i]},
    }


def _find_structured_root(root):
    """Return root (or single wrapper subdir) if it has Birds/Cats/Dogs with an images/ folder."""
    candidates = [root]
    child_dirs = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    child_imgs = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if len(child_dirs) == 1 and not child_imgs:
        candidates.append(child_dirs[0])
    for cand in candidates:
        sp_dirs = [d for d in cand.iterdir() if d.is_dir() and d.name.lower() in GROUP_TO_SPECIES]
        if any("images" in _dir_map(d) for d in sp_dirs):
            return cand
    return None


def discover_test_inputs(test_dir, known_birds=None, known_pets=None):
    """Discover real test images (NEVER masks/bboxes) and optional ground truth.

    Returns (df, layout_mode) where layout_mode is one of:
      - "structured_dataset": {Birds,Cats,Dogs}/images/[<subclass>/]* with optional masks/ & bboxes/
      - "class_subfolders": species/subclass folders without images/ wrapper
      - "flat_unlabeled": plain folder of images with no GT labels
    """
    cols = [
        "path", "rel_path", "species", "subclass", "mask_path", "bbox_path",
        "has_species_gt", "has_subclass_gt", "has_mask_gt", "has_bbox_gt",
    ]
    root = Path(test_dir)
    if not root.is_dir():
        return pd.DataFrame(columns=cols), "flat_unlabeled"

    # Case A: Structured dataset layout (at root or 1 level inside a single wrapper dir)
    struct_root = _find_structured_root(root)
    if struct_root is not None:
        rows = []
        for sp_dir in sorted(struct_root.iterdir(), key=lambda p: p.name.lower()):
            if not sp_dir.is_dir() or sp_dir.name.lower() not in GROUP_TO_SPECIES:
                continue
            sp = GROUP_TO_SPECIES[sp_dir.name.lower()]
            sp_sub = _dir_map(sp_dir)
            images_dir = sp_sub.get("images")
            if images_dir is None:
                continue
            masks_root = sp_sub.get("masks")
            bboxes_root = sp_sub.get("bboxes")
            mask_dirs = _dir_map(masks_root) if masks_root is not None else {}
            bbox_dirs = _dir_map(bboxes_root) if bboxes_root is not None else {}

            # Images inside subclass subdirectories
            for cdir in sorted(_dir_map(images_dir).values(), key=lambda p: p.name.lower()):
                masks = _file_map(mask_dirs.get(cdir.name.lower()))
                boxes = _file_map(bbox_dirs.get(cdir.name.lower()))
                for f in sorted(cdir.iterdir(), key=lambda p: p.name.lower()):
                    if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
                        continue
                    k = f.stem.lower()
                    mp = str(masks[k]) if k in masks else ""
                    bp = str(boxes[k]) if k in boxes else ""
                    rows.append({
                        "path": str(f),
                        "rel_path": str(f.relative_to(root)),
                        "species": sp,
                        "subclass": cdir.name,
                        "mask_path": mp,
                        "bbox_path": bp,
                        "has_species_gt": True,
                        "has_subclass_gt": True,
                        "has_mask_gt": bool(mp),
                        "has_bbox_gt": bool(bp),
                    })

            # Images directly inside images/
            root_masks = _file_map(masks_root)
            root_boxes = _file_map(bboxes_root)
            for f in sorted(images_dir.iterdir(), key=lambda p: p.name.lower()):
                if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
                    continue
                k = f.stem.lower()
                mp = str(root_masks[k]) if k in root_masks else ""
                bp = str(root_boxes[k]) if k in root_boxes else ""
                rows.append({
                    "path": str(f),
                    "rel_path": str(f.relative_to(root)),
                    "species": sp,
                    "subclass": "",
                    "mask_path": mp,
                    "bbox_path": bp,
                    "has_species_gt": True,
                    "has_subclass_gt": False,
                    "has_mask_gt": bool(mp),
                    "has_bbox_gt": bool(bp),
                })

        return pd.DataFrame(rows, columns=cols), "structured_dataset"

    # Case B: Simple class subfolders or flat unlabeled folder
    known_map = {}
    if known_birds:
        for c in known_birds:
            known_map[c.lower()] = ("bird", c)
    if known_pets:
        for c, sp in known_pets:
            known_map[c.lower()] = (sp, c)

    rows = []
    for f in list_images(root):
        rel = f.relative_to(root)
        parts = rel.parts
        sp, sub = "", ""
        if len(parts) >= 3 and parts[0].lower() in GROUP_TO_SPECIES and parts[1].lower() not in {"images", "image"}:
            sp = GROUP_TO_SPECIES[parts[0].lower()]
            sub = parts[1]
        elif len(parts) == 2 and parts[0].lower() in GROUP_TO_SPECIES:
            sp = GROUP_TO_SPECIES[parts[0].lower()]
        elif len(parts) >= 2 and parts[-2].lower() in known_map:
            sp, sub = known_map[parts[-2].lower()]
        rows.append({
            "path": str(f),
            "rel_path": str(rel),
            "species": sp,
            "subclass": sub,
            "mask_path": "",
            "bbox_path": "",
            "has_species_gt": bool(sp),
            "has_subclass_gt": bool(sub),
            "has_mask_gt": False,
            "has_bbox_gt": False,
        })

    df = pd.DataFrame(rows, columns=cols)
    layout = "class_subfolders" if (not df.empty and df["has_species_gt"].any()) else "flat_unlabeled"
    return df, layout


def colorize_mask(class_map):
    return SEG_COLORS[np.clip(class_map, 0, len(SEG_COLORS) - 1)]


def apply_mask(img, mask):
    arr = np.array(img).copy()
    arr[~mask] = 0
    return Image.fromarray(arr)


def crop_with_margin(img, box, margin=0.10):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, y1 = max(0.0, x1 - margin * w), max(0.0, y1 - margin * h)
    x2, y2 = min(float(img.width), x2 + margin * w), min(float(img.height), y2 + margin * h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return img
    return img.crop((int(x1), int(y1), int(math.ceil(x2)), int(math.ceil(y2))))


def pad_to_square(img, fill=0):
    w, h = img.size
    s = max(w, h)
    out = Image.new("RGB", (s, s), (fill, fill, fill))
    out.paste(img, ((s - w) // 2, (s - h) // 2))
    return out


def mask_bbox(mask):
    ys, xs = np.where(mask)
    return None if len(xs) == 0 else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def segmented_crop(img, mask, margin=SEG_CROP_MARGIN):
    """Bird segmented crop (notebook 04): black background + crop around mask bbox."""
    out = apply_mask(img, mask)
    b = mask_bbox(mask)
    return crop_with_margin(out, b, margin) if b is not None else out


def tight_mask_bbox(mask, margin=0.10):
    """Cat/dog tight mask bbox (notebook 05): keeps CC >= 5% of max component area."""
    h, w = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if num_labels <= 1:
        return 0, 0, w, h
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    keep = np.zeros_like(mask, dtype=bool)
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= 0.05 * max_area:
            keep |= (labels == idx)
    ys, xs = np.where(keep)
    if len(xs) == 0:
        return 0, 0, w, h
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1
    return (
        max(0, int(x1 - margin * bw)),
        max(0, int(y1 - margin * bh)),
        min(w, int(math.ceil(x2 + margin * bw))),
        min(h, int(math.ceil(y2 + margin * bh))),
    )


def make_seg_image(img, mask, margin=0.10):
    """Cat/dog segmented input (notebook 05): black background + CC-filtered tight crop."""
    arr = np.array(img).copy()
    arr[~mask] = 0
    x1, y1, x2, y2 = tight_mask_bbox(mask, margin=margin)
    return Image.fromarray(arr[y1:y2, x1:x2])


def center_crop_frac(img, frac):
    if frac >= 0.999:
        return img
    w, h = img.size
    cw, ch = int(round(w * frac)), int(round(h * frac))
    return img.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))


def foreground_from_classmap(class_map, species):
    m = class_map == SEG_CLASSES.index(species)
    if m.sum() < 50:
        m = class_map > 0
    if m.sum() < 50:
        m = np.ones_like(class_map, dtype=bool)
    return m


# ==========================================================================
# Model discovery
# ==========================================================================
def find_model(models_dir, *names):
    models_dir = Path(models_dir)
    for name in names:
        direct = models_dir / name
        if direct.exists():
            return direct
    for name in names:
        hits = sorted(models_dir.rglob(name))
        if hits:
            return hits[0]
    return None


def find_catdog_checkpoints(models_dir, mode="seg"):
    models_dir = Path(models_dir)
    hits = sorted(models_dir.rglob(f"catdog_{mode}_*.pt"))
    return [p for p in hits if not p.name.endswith("_logits.pt")]


def ensure_segformer(models_dir):
    existing = find_model(models_dir, "segmentation_segformer.pt")
    if existing is not None:
        return existing
    dst_dir = Path(models_dir) / "stage 2 (seg)"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "segmentation_segformer.pt"
    log(f"Downloading segmentation_segformer.pt -> {dst} ...", flush=True)
    try:
        urllib.request.urlretrieve(SEGFORMER_RELEASE_URL, dst)
        log(f"Downloaded {dst.stat().st_size / 1e6:.1f} MB", flush=True)
        return dst
    except Exception as e:
        log(f"WARNING: could not download segmentation_segformer.pt ({e}); falling back to UNet++ only.", flush=True)
        if dst.exists():
            dst.unlink()
        return None


# ==========================================================================
# Stage 1: ConvNeXt-Tiny parent classifier (notebook 01)
# ==========================================================================
@torch.inference_mode()
def run_stage1_from_paths(model_path, image_paths, batch_size=64, workers=4):
    import timm
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model.eval().to(DEVICE)
    tf = T.Compose([
        T.Resize(int(ck["img_size"] * 1.14)),
        T.CenterCrop(ck["img_size"]),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    classes = ck["classes"]
    total = len(image_paths)

    def _exec(bs):
        species_out, conf_out = [], []
        t0 = time.time()
        for i in range(0, total, bs):
            batch_imgs = load_rgb_batch(image_paths[i:i + bs], workers=workers)
            x = torch.stack([tf(im) for im in batch_imgs]).to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                p = (
                    model(x).float().softmax(1)
                    + model(torch.flip(x, dims=[3])).float().softmax(1)
                ) / 2.0
            for row in p.cpu().numpy():
                j = int(row.argmax())
                species_out.append(classes[j])
                conf_out.append(float(row[j]))
            done = min(i + bs, total)
            if total >= 256 and (done % 256 == 0 or done == total):
                el = time.time() - t0
                log(f"  [Stage 1] {done}/{total} | {el:.1f}s | ETA {fmt_eta(el, done, total)}", flush=True)
        return species_out, conf_out

    try:
        return run_with_oom_backoff(_exec, batch_size, label="Stage 1")
    finally:
        del model
        free_gpu()


# ==========================================================================
# Stage 2a: 4-class Segmentation — UNet++ EffV2-M + SegFormer-B2 (notebook 02)
# ==========================================================================
def load_unetpp(path):
    import segmentation_models_pytorch as smp
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = smp.UnetPlusPlus(
        encoder_name=ck["encoder"],
        encoder_weights=None,
        classes=len(ck.get("classes", SEG_CLASSES)),
        decoder_channels=(256, 128, 64, 32, 16),
    )
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def _remap_segformer_state_dict(sd, target_keys):
    """Bidirectional key remap between transformers 4.x/5.x SegFormer naming."""
    if set(sd.keys()) == set(target_keys):
        return sd
    out = {}
    if any(k.startswith("segformer.stages.") for k in sd) and any(k.startswith("segformer.encoder.") for k in target_keys):
        for k, v in sd.items():
            nk = re.sub(r"^segformer\.stages\.(\d+)\.patch_embeddings\.", r"segformer.encoder.patch_embeddings.\1.", k)
            nk = re.sub(r"^segformer\.stages\.(\d+)\.layer_norm\.", r"segformer.encoder.layer_norm.\1.", nk)
            nk = re.sub(r"^segformer\.stages\.(\d+)\.blocks\.(\d+)\.", r"segformer.encoder.block.\1.\2.", nk)
            nk = (
                nk.replace(".layernorm_before.", ".layer_norm_1.")
                .replace(".layernorm_after.", ".layer_norm_2.")
                .replace(".attention.q_proj.", ".attention.self.query.")
                .replace(".attention.k_proj.", ".attention.self.key.")
                .replace(".attention.v_proj.", ".attention.self.value.")
                .replace(".attention.o_proj.", ".attention.output.dense.")
                .replace(".attention.sequence_reduction.sequence_reduction.", ".attention.self.sr.")
                .replace(".attention.sequence_reduction.layer_norm.", ".attention.self.layer_norm.")
                .replace(".mlp.fc1.", ".mlp.dense1.")
                .replace(".mlp.fc2.", ".mlp.dense2.")
            )
            nk = re.sub(r"^decode_head\.linear_projections\.(\d+)\.", r"decode_head.linear_c.\1.", nk)
            out[nk] = v
        return out
    if any(k.startswith("segformer.encoder.") for k in sd) and any(k.startswith("segformer.stages.") for k in target_keys):
        for k, v in sd.items():
            nk = re.sub(r"^segformer\.encoder\.patch_embeddings\.(\d+)\.", r"segformer.stages.\1.patch_embeddings.", k)
            nk = re.sub(r"^segformer\.encoder\.layer_norm\.(\d+)\.", r"segformer.stages.\1.layer_norm.", nk)
            nk = re.sub(r"^segformer\.encoder\.block\.(\d+)\.(\d+)\.", r"segformer.stages.\1.blocks.\2.", nk)
            nk = (
                nk.replace(".layer_norm_1.", ".layernorm_before.")
                .replace(".layer_norm_2.", ".layernorm_after.")
                .replace(".attention.self.query.", ".attention.q_proj.")
                .replace(".attention.self.key.", ".attention.k_proj.")
                .replace(".attention.self.value.", ".attention.v_proj.")
                .replace(".attention.output.dense.", ".attention.o_proj.")
                .replace(".attention.self.sr.", ".attention.sequence_reduction.sequence_reduction.")
                .replace(".attention.self.layer_norm.", ".attention.sequence_reduction.layer_norm.")
                .replace(".mlp.dense1.", ".mlp.fc1.")
                .replace(".mlp.dense2.", ".mlp.fc2.")
            )
            nk = re.sub(r"^decode_head\.linear_c\.(\d+)\.", r"decode_head.linear_projections.\1.", nk)
            out[nk] = v
        return out
    return sd


def load_segformer(path):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = SegformerForSemanticSegmentation(SegformerConfig.from_dict(ck["config"]))
    sd = _remap_segformer_state_dict(ck["state_dict"], model.state_dict().keys())
    model.load_state_dict(sd, strict=True)
    return model.eval()


@torch.inference_mode()
def _seg_predict_probs_ms_tta(net, imgs, norm_fn, scales, is_sf=False, batch_size=4, out_size=(512, 512)):
    """Move net to GPU, run multi-scale + flip TTA with OOM backoff, return fp16 probs on CPU."""
    net.to(DEVICE).eval()
    max_s = max(scales)
    to_t = T.Compose([T.Resize((max_s, max_s), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor()])

    def _exec(bs):
        probs_all = []
        for i in range(0, len(imgs), bs):
            chunk = imgs[i:i + bs]
            x01 = torch.stack([to_t(im) for im in chunk]).to(DEVICE, non_blocking=True)
            prob_sum = None
            for s in scales:
                xs = x01 if x01.shape[-1] == s else F.interpolate(x01, size=(s, s), mode="bilinear", align_corners=False)
                xn = norm_fn(xs)
                for flip in (False, True):
                    inp = xn.flip(3) if flip else xn
                    with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                        lg = net(pixel_values=inp).logits if is_sf else net(inp)
                    if flip:
                        lg = lg.flip(3)
                    p = F.interpolate(lg.float(), size=out_size, mode="bilinear", align_corners=False).softmax(1)
                    prob_sum = p if prob_sum is None else prob_sum + p
            probs_all.append((prob_sum / (2.0 * len(scales))).half().cpu())
        return torch.cat(probs_all, dim=0)

    try:
        return run_with_oom_backoff(_exec, batch_size, label="SegFormer" if is_sf else "UNet++")
    finally:
        net.to("cpu")
        free_gpu()


def run_segmentation_chunked(
    unetpp_path, segformer_path, image_paths, save_dir=None,
    gt_mask_paths=None, gt_species=None,
    scales=(512, 640), batch_size=4, chunk_size=32, workers=4,
):
    """Low-RAM streaming UNet++ + SegFormer-B2 multi-scale TTA ensemble returning PNG-encoded masks.

    When gt_mask_paths and gt_species are supplied, accumulates 4x4 segmentation confusion matrix
    and per-image foreground IoU/Dice on the fly (never leaking GT into model inputs).
    """
    use_ens = segformer_path is not None
    unet_model = load_unetpp(unetpp_path)
    sf_model = load_segformer(segformer_path) if use_ens else None
    im_mean = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
    im_std = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)
    w_u, w_s = SEG_ENSEMBLE_WEIGHTS

    total = len(image_paths)
    n_chunks = math.ceil(total / chunk_size)
    encoded_maps = []
    cm_seg = np.zeros((4, 4), dtype=np.int64)
    has_gt = gt_mask_paths is not None and gt_species is not None
    per_img_seg = {}
    gt_evaluated = 0
    t0 = time.time()

    for c_idx, start in enumerate(range(0, total, chunk_size), start=1):
        end = min(start + chunk_size, total)
        chunk_paths = image_paths[start:end]
        chunk_imgs = load_rgb_batch(chunk_paths, workers=workers)

        p_u = _seg_predict_probs_ms_tta(
            unet_model, chunk_imgs, lambda z: (z - 0.5) / 0.5,
            scales=scales, is_sf=False, batch_size=batch_size,
        )
        if use_ens:
            p_s = _seg_predict_probs_ms_tta(
                sf_model, chunk_imgs, lambda z: (z - im_mean) / im_std,
                scales=scales, is_sf=True, batch_size=batch_size,
            )
            p_blend = w_u * p_u.float() + w_s * p_s.float()
            del p_u, p_s
        else:
            p_blend = p_u.float()
            del p_u

        for offset, (p_img, im, pb) in enumerate(zip(chunk_paths, chunk_imgs, p_blend)):
            g_idx = start + offset
            pb_full = F.interpolate(pb[None], size=(im.height, im.width), mode="bilinear", align_corners=False)
            pred_cm = pb_full[0].argmax(0).byte().cpu().numpy()
            if save_dir is not None:
                Image.fromarray(colorize_mask(pred_cm)).save(Path(save_dir) / f"{Path(p_img).stem}_segmentation.png")
            if has_gt and gt_mask_paths[g_idx] and gt_species[g_idx] in SPECIES_TO_SEG_ID:
                fg = load_mask(gt_mask_paths[g_idx], (im.width, im.height))
                cls_id = SPECIES_TO_SEG_ID[gt_species[g_idx]]
                gt_cm = fg.astype(np.int64) * cls_id
                cm_seg += np.bincount(gt_cm.ravel() * 4 + pred_cm.astype(np.int64).ravel(), minlength=16).reshape(4, 4)
                pred_fg = pred_cm == cls_id
                inter = int(np.logical_and(fg, pred_fg).sum())
                union = int(np.logical_or(fg, pred_fg).sum())
                denom = int(fg.sum()) + int(pred_fg.sum())
                per_img_seg[g_idx] = (
                    (inter / union) if union > 0 else 1.0,
                    (2.0 * inter / denom) if denom > 0 else 1.0,
                )
                gt_evaluated += 1
            encoded_maps.append(encode_mask_png(pred_cm))

        del chunk_imgs, p_blend
        gc.collect()
        if n_chunks > 1:
            el = time.time() - t0
            extra = ""
            if gt_evaluated > 0:
                m_now = metrics_from_cm(cm_seg)
                extra = f" | mIoU {m_now['mIoU']:.4f} pixAcc {m_now['pixel_acc']:.4f}"
            log(f"  [Stage 2a] chunk {c_idx}/{n_chunks} ({end}/{total} imgs){extra} | {el:.1f}s | ETA {fmt_eta(el, end, total)} | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    del unet_model, sf_model
    free_gpu()
    seg_metrics = metrics_from_cm(cm_seg) if gt_evaluated > 0 else None
    if seg_metrics is not None:
        seg_metrics["n_evaluated"] = gt_evaluated
        seg_metrics["mean_fg_iou"] = float(np.mean([v[0] for v in per_img_seg.values()]))
        seg_metrics["mean_fg_dice"] = float(np.mean([v[1] for v in per_img_seg.values()]))
    return encoded_maps, seg_metrics, per_img_seg


# ==========================================================================
# Stage 2b: YOLO26x Bird Detector (notebook 03)
# ==========================================================================
def run_bird_detection_from_paths(yolo_path, bird_paths, imgsz=768, conf=0.01, augment=True, batch_size=4, workers=4):
    from ultralytics import YOLO
    try:
        from ultralytics.utils import LOGGER as _YOLO_LOGGER
        _YOLO_LOGGER.setLevel(logging.ERROR)
    except Exception:
        pass
    yolo = YOLO(str(yolo_path))
    device_arg = 0 if DEVICE.type == "cuda" else "cpu"
    total = len(bird_paths)
    detections = []
    t0 = time.time()
    bs = max(1, int(batch_size))
    idx = 0
    while idx < total:
        end = min(idx + bs, total)
        chunk_imgs = load_rgb_batch(bird_paths[idx:end], workers=workers)
        bgr_list = [np.array(im)[:, :, ::-1] for im in chunk_imgs]
        try:
            results = yolo.predict(
                bgr_list, imgsz=imgsz, conf=conf, augment=augment,
                half=USE_AMP, verbose=False, device=device_arg,
            )
        except Exception as e:
            if not _is_oom_error(e) or bs <= 1:
                raise
            next_bs = max(1, bs // 2)
            log(f"  [Stage 2b] CUDA OOM at batch_size={bs} -> retrying with batch_size={next_bs}", flush=True)
            free_gpu()
            bs = next_bs
            continue
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                detections.append(None)
                continue
            j = int(r.boxes.conf.argmax())
            x1, y1, x2, y2 = r.boxes.xyxy[j].tolist()
            detections.append((x1, y1, x2, y2, float(r.boxes.conf[j])))
        idx = end
        if total >= 100 and (idx % 100 == 0 or idx == total or (idx // 100 != (idx - bs) // 100)):
            el = time.time() - t0
            log(f"  [Stage 2b] YOLO26x {idx}/{total} | {el:.1f}s | ETA {fmt_eta(el, idx, total)} | peak VRAM {peak_vram_mb():.0f} MB", flush=True)
    del yolo
    free_gpu()
    return detections


# ==========================================================================
# Stage 3a: From-scratch ResNet-12 Bird Few-Shot Network (notebook 04)
# ==========================================================================
class ResBlock(nn.Module):
    def __init__(self, cin, cout, drop=0.0, block_drop=0.0, block_size=5):
        super().__init__()
        self.block_drop, self.block_size = block_drop, block_size
        self.convs = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
        )
        self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.LeakyReLU(0.1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.pool(self.act(self.convs(x) + self.shortcut(x))))


class ScratchFewShotNet(nn.Module):
    def __init__(self, emb_dim=512, widths=(64, 160, 320, 640), drop=0.1, block_drop=0.0):
        super().__init__()
        layers, cin = [], 3
        for i, w in enumerate(widths):
            layers.append(ResBlock(cin, w, drop, block_drop if i >= len(widths) - 2 else 0.0))
            cin = w
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(cin, emb_dim), nn.BatchNorm1d(emb_dim))
        self.register_buffer("center", torch.zeros(emb_dim))

    def forward(self, x, use_head=True):
        f = F.adaptive_avg_pool2d(self.backbone(x), 1).flatten(1)
        if not use_head:
            return F.normalize(f, dim=-1)
        e = F.normalize(self.head(f), dim=-1)
        return F.normalize(e - self.center, dim=-1)


def load_bird_resnet12(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") != "resnet12_scratch":
        raise ValueError(f"Expected resnet12_scratch checkpoint, got {ck.get('arch')} in {path}")
    model = ScratchFewShotNet(ck["emb_dim"], tuple(ck["widths"]))
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.eval().to(DEVICE), ck


def bird_fewshot_input(img, mode, box=None, mask=None, margin=0.10, seg_crop=True):
    if mode == "crop":
        img = crop_with_margin(img, box, margin) if box is not None else img
    elif mask is not None:
        img = segmented_crop(img, mask, margin=margin) if seg_crop else apply_mask(img, mask)
    return pad_to_square(img, fill=0)


def bird_scores(emb, ck):
    s_proto = emb @ F.normalize(ck["prototypes"].float(), dim=-1).t()
    cw = ck.get("class_weights")
    if cw is not None:
        s_cls = emb @ F.normalize(cw.float(), dim=-1).t()
        mode = ck.get("score_mode", "proto")
        if mode == "proto+classifier":
            return 0.5 * (s_proto + s_cls)
        if mode == "classifier":
            return s_cls
    return s_proto


@torch.inference_mode()
def embed_birds_from_paths(
    ckpt_path, bird_paths, mode, boxes=None, encoded_maps=None,
    det_min_conf=0.25, batch_size=64, tta=True, workers=4, return_vis_pngs=False,
):
    model, ck = load_bird_resnet12(ckpt_path)
    img_size = int(ck["img_size"])
    margin = float(ck.get("crop_margin", 0.10))
    seg_crop = bool(ck.get("seg_crop", True))
    tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    total = len(bird_paths)

    def _exec(bs):
        embs = []
        vis_pngs = [] if return_vis_pngs else None
        t0 = time.time()
        for i in range(0, total, bs):
            end = min(i + bs, total)
            raw_imgs = load_rgb_batch(bird_paths[i:end], workers=workers)
            batch_in = []
            for offset, im in enumerate(raw_imgs):
                j = i + offset
                if mode == "crop":
                    det = boxes[j]
                    box = det[:4] if (det is not None and det[4] >= det_min_conf) else None
                    inp = bird_fewshot_input(im, "crop", box=box, margin=margin)
                else:
                    cm = decode_mask_png(encoded_maps[j])
                    fg = foreground_from_classmap(cm, "bird")
                    inp = bird_fewshot_input(im, "seg", mask=fg, margin=SEG_CROP_MARGIN, seg_crop=seg_crop)
                if return_vis_pngs:
                    vis_pngs.append(encode_pil_png(inp))
                batch_in.append(tf(inp))
            x = torch.stack(batch_in).to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                e = model(x).float()
                if tta:
                    e = e + model(torch.flip(x, dims=[3])).float()
            embs.append(F.normalize(e, dim=-1).cpu())
            if total >= 256 and (end % 256 == 0 or end == total):
                el = time.time() - t0
                log(f"  [Stage 3a-{mode}] {end}/{total} | {el:.1f}s | ETA {fmt_eta(el, end, total)}", flush=True)
        return (torch.cat(embs) if embs else torch.zeros(0, ck["emb_dim"])), vis_pngs

    try:
        embs, vis_pngs = run_with_oom_backoff(_exec, batch_size, label=f"Stage 3a-{mode}")
    finally:
        del model
        free_gpu()
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    if return_vis_pngs:
        return embs, meta, vis_pngs
    return embs, meta


# ==========================================================================
# Stage 3b: Cat/Dog FineGrainedBreedNet (notebook 05)
# ==========================================================================
class GatedAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, max(64, dim // 4)),
            nn.Tanh(),
            nn.Linear(max(64, dim // 4), 1),
        )

    def forward(self, tokens):
        weights = torch.softmax(self.gate(tokens), dim=1)
        return (tokens * weights).sum(dim=1), weights


class FineGrainedBreedNet(nn.Module):
    def __init__(self, backbone_name, n_cat, n_dog, emb_dim=512, img_size=None, pass_img_size=False):
        super().__init__()
        import timm
        kwargs = {"pretrained": False, "num_classes": 0, "drop_path_rate": 0.0}
        if pass_img_size and img_size is not None:
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model(backbone_name, **kwargs)
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(False)

        feat_dim = self.backbone.num_features
        self.is_convnext = hasattr(self.backbone, "stages")
        if self.is_convnext:
            fi = self.backbone.feature_info
            stage2_dim = fi.channels()[-2] if hasattr(fi, "channels") else fi[-2]["num_chs"]
            self.stage2_proj = nn.Conv2d(stage2_dim, feat_dim, kernel_size=1, bias=False)
            n_layers = 2
        else:
            self.stage2_proj = None
            n_layers = 3

        self.layer_norms = nn.ModuleList([nn.LayerNorm(feat_dim) for _ in range(n_layers)])
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.attn_pool = GatedAttentionPool(feat_dim)
        self.proj = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Dropout(0.20),
            nn.Linear(feat_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )
        self.cat_head = nn.Linear(emb_dim, n_cat)
        self.dog_head = nn.Linear(emb_dim, n_dog)
        self.species_head = nn.Linear(emb_dim, 2)

    def forward(self, x):
        if self.is_convnext:
            final_feat, inters = self.backbone.forward_intermediates(
                x, indices=[-2, -1], norm=False, output_fmt="NCHW", intermediates_only=False
            )
            s2 = self.stage2_proj(F.adaptive_avg_pool2d(inters[0], final_feat.shape[-2:]))
            maps = [s2, inters[1]]
        else:
            final_feat, maps = self.backbone.forward_intermediates(
                x, indices=[-9, -5, -1], norm=True, output_fmt="NCHW", intermediates_only=False
            )
        global_tok = self.backbone.forward_head(final_feat, pre_logits=True)
        lw = torch.softmax(self.layer_weights, dim=0)
        patch_toks = 0.0
        for w, ln, fmap in zip(lw, self.layer_norms, maps):
            toks = fmap.flatten(2).transpose(1, 2)
            patch_toks = patch_toks + w * ln(toks)
        attn_tok, _ = self.attn_pool(patch_toks)
        emb = self.proj(torch.cat([global_tok, attn_tok], dim=-1))
        return self.cat_head(emb), self.dog_head(emb), self.species_head(emb)


@torch.inference_mode()
def run_catdog_ensemble_from_paths(
    ckpt_paths, pet_paths, pet_species, encoded_maps,
    views=CATDOG_DEFAULT_VIEWS, batch_size=4, workers=4,
):
    """Low-RAM streaming 6-view TTA across all FineGrainedBreedNet checkpoints with OOM backoff."""
    if not pet_paths or not ckpt_paths:
        return [], [], None, None

    def _prep_pet(args):
        p, sp, em = args
        im = load_rgb(p)
        cm = decode_mask_png(em)
        im = make_seg_image(im, foreground_from_classmap(cm, sp), margin=0.10)
        return encode_pil_png(pad_to_square(im, fill=0))

    items = list(zip(pet_paths, pet_species, encoded_maps))
    if workers > 1 and len(items) > 2:
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
            cached_pngs = list(ex.map(_prep_pet, items))
    else:
        cached_pngs = [_prep_pet(it) for it in items]

    total = len(cached_pngs)
    by_tag = {}
    classes_ref = None
    cls_species_ref = None
    sp_tensor = torch.tensor([0 if s == "cat" else 1 for s in pet_species], dtype=torch.long)

    for ckpt_path in ckpt_paths:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        classes = ck["classes"]
        class_species = ck["class_species"]
        n_cat = class_species.count("cat")
        n_dog = class_species.count("dog")
        classes_ref = classes
        cls_species_ref = class_species
        img_size = int(ck["img_size"])

        model = FineGrainedBreedNet(
            ck["backbone"], n_cat, n_dog,
            emb_dim=ck["emb_dim"], img_size=img_size, pass_img_size=ck["pass_img_size"],
        )
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        if LOW_VRAM:
            model = model.half()
        model.to(DEVICE)
        model_dtype = next(model.parameters()).dtype
        post = T.Compose([T.ToTensor(), T.Normalize(ck["mean"], ck["std"])])

        def _exec(bs):
            rest_sum = torch.zeros(total, len(classes), dtype=torch.float32)
            t0 = time.time()
            for i in range(0, total, bs):
                end = min(i + bs, total)
                sq_batch = [decode_pil_png(cached_pngs[j]) for j in range(i, end)]
                b_sp = sp_tensor[i:end]
                c_idx, d_idx = b_sp == 0, b_sp == 1
                for crop_frac, hflip in views:
                    batch_t = []
                    for im in sq_batch:
                        v = center_crop_frac(im, crop_frac)
                        if hflip:
                            v = ImageOps.mirror(v)
                        batch_t.append(post(v.resize((img_size, img_size), Image.BICUBIC)))
                    x = torch.stack(batch_t).to(DEVICE, dtype=model_dtype, non_blocking=True)
                    with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                        cat_lg, dog_lg, _ = model(x)
                    cat_lg, dog_lg = cat_lg.float().cpu(), dog_lg.float().cpu()
                    rest_lg = torch.full((end - i, len(classes)), -1e9, dtype=torch.float32)
                    if c_idx.any():
                        rest_lg[c_idx, :n_cat] = cat_lg[c_idx]
                    if d_idx.any():
                        rest_lg[d_idx, n_cat:] = dog_lg[d_idx]
                    rest_sum[i:end] += rest_lg
                if total >= 100 and (end % 100 == 0 or end == total or (end // 100 != i // 100)):
                    el = time.time() - t0
                    log(f"  [Stage 3b] {Path(ckpt_path).name} {end}/{total} | {el:.1f}s | ETA {fmt_eta(el, end, total)} | peak VRAM {peak_vram_mb():.0f} MB", flush=True)
            return rest_sum

        try:
            rest_sum = run_with_oom_backoff(_exec, batch_size, label="Stage 3b")
        finally:
            tag = ck.get("tag", Path(ckpt_path).stem)
            del model, ck
            free_gpu()

        by_tag.setdefault(tag, []).append(F.log_softmax(rest_sum / len(views), dim=1))

    del cached_pngs
    gc.collect()

    tag_lps = {tag: torch.stack(lps).mean(0) for tag, lps in by_tag.items()}
    if set(tag_lps.keys()) >= {"eva02_large", "dinov2_large"}:
        ens_lp = F.log_softmax(
            CATDOG_TAG_WEIGHTS["eva02_large"] * tag_lps["eva02_large"]
            + CATDOG_TAG_WEIGHTS["dinov2_large"] * tag_lps["dinov2_large"],
            dim=1,
        )
    else:
        ens_lp = F.log_softmax(torch.stack(list(tag_lps.values())).mean(0), dim=1)

    probs = ens_lp.exp()
    return (
        [classes_ref[int(r.argmax())] for r in probs],
        [float(r.max()) for r in probs],
        classes_ref,
        cls_species_ref,
    )


def box_iou(a, b):
    """Standard xyxy IoU for [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _load_catdog_classes(ckpt_path):
    if ckpt_path is None:
        return None, None
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = list(ck.get("classes", [])) or None
    cls_species = list(ck.get("class_species", [])) or None
    del ck
    return classes, cls_species


def evaluate_part1_outputs(
    df_in, layout_mode, records, seg_metrics, per_img_seg,
    dets_by_idx, bird_top5_by_idx, bird_classes, catdog_classes,
    det_min_conf, out_dir, bird_method,
):
    """Automatically evaluate Part 1 predictions against any discovered ground truth.

    Never leaks GT into model inputs. Reports strictly separate bird det vs seg methods
    (NO ensembling), plus known-classes-only breakdown whenever unseen subclasses appear.
    """
    n_sp = int(df_in["has_species_gt"].sum())
    n_sub = int(df_in["has_subclass_gt"].sum())
    n_mask = int(df_in["has_mask_gt"].sum())
    n_bbox = int(df_in["has_bbox_gt"].sum())
    if n_sp == 0 and n_sub == 0 and n_mask == 0 and n_bbox == 0:
        return None, "", ""

    bird_known_map = {c.lower(): c for c in bird_classes} if bird_classes is not None else None
    catdog_known_map = {c.lower(): c for c in catdog_classes} if catdog_classes is not None else None

    for i, r in enumerate(records):
        row = df_in.iloc[i]
        t_sp = row["species"] if row["has_species_gt"] else None
        t_sub = row["subclass"] if row["has_subclass_gt"] else None
        if t_sp is not None:
            r["true_species"] = t_sp
            r["species_correct"] = (r["species"] == t_sp)
        if i in per_img_seg:
            r["seg_iou"] = round(per_img_seg[i][0], 4)
            r["seg_dice"] = round(per_img_seg[i][1], 4)
        if t_sub is not None:
            r["true_subclass"] = t_sub
            if t_sp == "bird" and bird_known_map is not None:
                is_known = t_sub.lower() in bird_known_map
            elif t_sp in ("cat", "dog") and catdog_known_map is not None:
                is_known = t_sub.lower() in catdog_known_map
            else:
                is_known = None
            r["subclass_known"] = is_known
            if t_sp == "bird":
                d_ok = (r["species"] == "bird" and r.get("subclass_detection", "").lower() == t_sub.lower())
                s_ok = (r["species"] == "bird" and r.get("subclass_segmentation", "").lower() == t_sub.lower())
                r["e2e_det_correct"] = bool(d_ok)
                r["e2e_seg_correct"] = bool(s_ok)
                r["subclass_correct"] = bool(s_ok if bird_method == "seg" else d_ok)
                if i in bird_top5_by_idx:
                    r["det_top5_ok"] = bool(bird_top5_by_idx[i][0])
                    r["seg_top5_ok"] = bool(bird_top5_by_idx[i][1])
            else:
                ok = (r["species"] == t_sp and r.get("subclass", "").lower() == t_sub.lower())
                r["e2e_det_correct"] = bool(ok)
                r["e2e_seg_correct"] = bool(ok)
                r["subclass_correct"] = bool(ok)

    summary = {
        "layout_mode": layout_mode,
        "primary_bird_method": bird_method,
        "n_images": len(df_in),
        "gt_counts": {"species": n_sp, "subclass": n_sub, "masks": n_mask, "bboxes": n_bbox},
    }

    # Stage 1: Species classification
    if n_sp > 0:
        sp_to_i = {s: i for i, s in enumerate(SPECIES)}
        cm = [[0, 0, 0] for _ in range(3)]
        correct = 0
        per_species = {}
        for sp in SPECIES:
            sub = [r for i, r in enumerate(records) if df_in.iloc[i]["has_species_gt"] and df_in.iloc[i]["species"] == sp]
            if sub:
                c = sum(1 for r in sub if r["species"] == sp)
                per_species[sp] = {"correct": c, "total": len(sub), "acc": round(c / len(sub), 6)}
        for i, r in enumerate(records):
            if not df_in.iloc[i]["has_species_gt"]:
                continue
            t_sp = df_in.iloc[i]["species"]
            cm[sp_to_i[t_sp]][sp_to_i[r["species"]]] += 1
            if r["species"] == t_sp:
                correct += 1
        summary["stage1"] = {
            "acc": round(correct / n_sp, 6),
            "correct": correct,
            "total": n_sp,
            "per_species": per_species,
            "confusion_matrix_labels": SPECIES,
            "confusion_matrix": cm,
        }

    # Stage 2a: 4-class segmentation (already accumulated chunk-by-chunk during Stage 2a)
    if seg_metrics is not None:
        summary["stage2a_segmentation"] = {
            "n_evaluated": int(seg_metrics["n_evaluated"]),
            "pixel_acc": round(seg_metrics["pixel_acc"], 6),
            "mIoU": round(seg_metrics["mIoU"], 6),
            "mDice": round(seg_metrics["mDice"], 6),
            "mean_fg_iou": round(seg_metrics["mean_fg_iou"], 6),
            "mean_fg_dice": round(seg_metrics["mean_fg_dice"], 6),
            "IoU": {k: round(v, 6) for k, v in seg_metrics["IoU"].items()},
            "Dice": {k: round(v, 6) for k, v in seg_metrics["Dice"].items()},
        }

    # Stage 2b: Bird detection IoU vs ground-truth bboxes
    if n_bbox > 0:
        routed_ious, all_ious = [], []
        no_det = 0
        total_bb = 0
        for i, r in enumerate(records):
            row = df_in.iloc[i]
            if not row["has_bbox_gt"] or row["species"] != "bird":
                continue
            gt_box = read_bbox(row["bbox_path"])
            if gt_box is None:
                continue
            total_bb += 1
            if r["species"] == "bird":
                det = dets_by_idx.get(i)
                if det is not None and det[4] >= det_min_conf:
                    iou = box_iou(gt_box, det[:4])
                else:
                    iou = 0.0
                    no_det += 1
                routed_ious.append(iou)
                all_ious.append(iou)
                r["det_iou"] = round(iou, 4)
            else:
                all_ious.append(0.0)
        if total_bb > 0:
            summary["stage2b_bird_detection"] = {
                "routed_true_birds": len(routed_ious),
                "total_true_birds_with_bbox": total_bb,
                "mean_IoU_routed": round(float(np.mean(routed_ious)), 6) if routed_ious else 0.0,
                "acc_IoU>=0.50_routed": round(float(np.mean([v >= 0.50 for v in routed_ious])), 6) if routed_ious else 0.0,
                "acc_IoU>=0.75_routed": round(float(np.mean([v >= 0.75 for v in routed_ious])), 6) if routed_ious else 0.0,
                "mean_IoU_all_gt_birds": round(float(np.mean(all_ious)), 6),
                "acc_IoU>=0.50_all_gt_birds": round(float(np.mean([v >= 0.50 for v in all_ious])), 6),
                "acc_IoU>=0.75_all_gt_birds": round(float(np.mean([v >= 0.75 for v in all_ious])), 6),
                f"no_detection_at_conf{det_min_conf}": no_det,
            }

    # Unseen class inventory
    unseen_counts = {}
    if n_sub > 0:
        for i, r in enumerate(records):
            row = df_in.iloc[i]
            if row["has_subclass_gt"] and r.get("subclass_known") is False:
                key = f"{row['species']}/{row['subclass']}"
                unseen_counts[key] = unseen_counts.get(key, 0) + 1
    summary["unseen_subclasses"] = dict(sorted(unseen_counts.items()))
    summary["n_unseen_images"] = sum(unseen_counts.values())

    # Stage 3a (Birds) & 3b (Cats/Dogs): all GT & known-classes-only
    def _bird_stats(pair_list):
        if not pair_list:
            return None
        n_t = len(pair_list)
        routed = [(i, r) for i, r in pair_list if r["species"] == "bird"]
        det_t1_all = sum(1 for i, r in pair_list if r["species"] == "bird" and r.get("subclass_detection", "").lower() == df_in.iloc[i]["subclass"].lower())
        seg_t1_all = sum(1 for i, r in pair_list if r["species"] == "bird" and r.get("subclass_segmentation", "").lower() == df_in.iloc[i]["subclass"].lower())
        det_t5_all = sum(1 for i, r in pair_list if r.get("det_top5_ok") is True)
        seg_t5_all = sum(1 for i, r in pair_list if r.get("seg_top5_ok") is True)
        return {
            "n_total": n_t,
            "n_routed": len(routed),
            "det_top1_acc_all": round(det_t1_all / n_t, 6),
            "seg_top1_acc_all": round(seg_t1_all / n_t, 6),
            "det_top5_acc_all": round(det_t5_all / n_t, 6),
            "seg_top5_acc_all": round(seg_t5_all / n_t, 6),
            "det_top1_acc_routed": round(det_t1_all / len(routed), 6) if routed else None,
            "seg_top1_acc_routed": round(seg_t1_all / len(routed), 6) if routed else None,
        }

    def _pet_stats(pair_list):
        if not pair_list:
            return None
        c_list = [(i, r) for i, r in pair_list if df_in.iloc[i]["species"] == "cat"]
        d_list = [(i, r) for i, r in pair_list if df_in.iloc[i]["species"] == "dog"]
        p_ok = sum(1 for i, r in pair_list if r["species"] == df_in.iloc[i]["species"] and r.get("subclass", "").lower() == df_in.iloc[i]["subclass"].lower())
        p_routed = [(i, r) for i, r in pair_list if r["species"] == df_in.iloc[i]["species"]]
        c_ok = sum(1 for i, r in c_list if r["species"] == "cat" and r.get("subclass", "").lower() == df_in.iloc[i]["subclass"].lower())
        d_ok = sum(1 for i, r in d_list if r["species"] == "dog" and r.get("subclass", "").lower() == df_in.iloc[i]["subclass"].lower())
        return {
            "n_total": len(pair_list),
            "n_routed": len(p_routed),
            "catdog_seg_acc_all": round(p_ok / len(pair_list), 6),
            "catdog_seg_acc_routed": round(p_ok / len(p_routed), 6) if p_routed else None,
            "cat_seg_acc_all": round(c_ok / len(c_list), 6) if c_list else None,
            "dog_seg_acc_all": round(d_ok / len(d_list), 6) if d_list else None,
        }

    def _e2e_block(pair_list):
        if not pair_list:
            return None
        res = {}
        for pipe_name, col in (("bird_det_pipeline", "e2e_det_correct"), ("bird_seg_pipeline", "e2e_seg_correct")):
            ok_all = sum(1 for _, r in pair_list if r.get(col) is True)
            blk = {"overall_correct": ok_all, "overall_total": len(pair_list), "overall_exact_acc": round(ok_all / len(pair_list), 6)}
            for sp in SPECIES:
                sub = [(i, r) for i, r in pair_list if df_in.iloc[i]["species"] == sp]
                if sub:
                    c = sum(1 for _, r in sub if r.get(col) is True)
                    blk[f"{sp}_e2e_correct"] = c
                    blk[f"{sp}_e2e_total"] = len(sub)
                    blk[f"{sp}_e2e_acc"] = round(c / len(sub), 6)
            res[pipe_name] = blk
        return res

    if n_sub > 0:
        sub_all = [(i, r) for i, r in enumerate(records) if df_in.iloc[i]["has_subclass_gt"]]
        sub_known = [(i, r) for i, r in sub_all if r.get("subclass_known") is not False]

        b_all = [(i, r) for i, r in sub_all if df_in.iloc[i]["species"] == "bird"]
        b_known = [(i, r) for i, r in sub_known if df_in.iloc[i]["species"] == "bird"]
        if b_all:
            summary["stage3a_bird_recognition"] = {
                "all": _bird_stats(b_all),
                "known_only": _bird_stats(b_known) if len(b_known) != len(b_all) else None,
                "n_unseen": len(b_all) - len(b_known),
            }

        p_all = [(i, r) for i, r in sub_all if df_in.iloc[i]["species"] in ("cat", "dog")]
        p_known = [(i, r) for i, r in sub_known if df_in.iloc[i]["species"] in ("cat", "dog")]
        if p_all:
            summary["stage3b_catdog_recognition"] = {
                "all": _pet_stats(p_all),
                "known_only": _pet_stats(p_known) if len(p_known) != len(p_all) else None,
                "n_unseen": len(p_all) - len(p_known),
            }

        summary["end_to_end"] = _e2e_block(sub_all)
        if len(sub_known) != len(sub_all):
            summary["end_to_end_known_only"] = _e2e_block(sub_known)

    out_json = Path(out_dir) / "evaluation_summary.json"
    out_txt = Path(out_dir) / "evaluation_summary.txt"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_text, banner_text = format_eval_report(summary, det_min_conf=det_min_conf, out_json=out_json, out_txt=out_txt)
    out_txt.write_text(report_text + "\n", encoding="utf-8")
    return summary, report_text, banner_text


def format_eval_report(summary, det_min_conf=0.25, out_json=None, out_txt=None):
    """Build (report_text, banner_text) from an evaluation summary dict."""
    n_imgs = summary.get("n_images", 0)
    unseen_counts = summary.get("unseen_subclasses", {})
    lines = [f"Results ({n_imgs} images):"]
    b1_parts = []
    b2_parts = []
    if "stage1" in summary:
        s1 = summary["stage1"]
        parts = ", ".join(f"{k}: {v['correct']}/{v['total']}" for k, v in s1["per_species"].items())
        lines.append(f"  Stage 1 (species): {100*s1['acc']:.2f}% ({s1['correct']}/{s1['total']}) [{parts}]")
        b1_parts.append(f"S1: {100*s1['acc']:.2f}% ({s1['correct']}/{s1['total']})")
    if "stage2a_segmentation" in summary:
        s2 = summary["stage2a_segmentation"]
        lines.append(
            f"  Stage 2a (segmentation): mIoU {100*s2['mIoU']:.2f}%, "
            f"pixel acc {100*s2['pixel_acc']:.2f}%, mDice {100*s2['mDice']:.2f}%"
        )
        b1_parts.append(f"S2a mIoU: {100*s2['mIoU']:.2f}%")
    if "stage2b_bird_detection" in summary:
        sd = summary["stage2b_bird_detection"]
        miss_key = f"no_detection_at_conf{det_min_conf}"
        lines.append(
            f"  Stage 2b (bird detection): mean IoU {100*sd['mean_IoU_all_gt_birds']:.2f}%, "
            f"IoU>=0.5: {100*sd['acc_IoU>=0.50_all_gt_birds']:.2f}%, "
            f"IoU>=0.75: {100*sd['acc_IoU>=0.75_all_gt_birds']:.2f}% "
            f"(misses: {sd.get(miss_key, 0)})"
        )
        b1_parts.append(f"S2b IoU: {100*sd['mean_IoU_all_gt_birds']:.2f}%")
    if "stage3a_bird_recognition" in summary:
        sb = summary["stage3a_bird_recognition"]
        ba = sb["all"]
        lines.append(f"  Stage 3a (birds, det): {100*ba['det_top1_acc_all']:.2f}% top-1, {100*ba['det_top5_acc_all']:.2f}% top-5")
        lines.append(f"  Stage 3a (birds, seg): {100*ba['seg_top1_acc_all']:.2f}% top-1, {100*ba['seg_top5_acc_all']:.2f}% top-5")
        if sb["known_only"]:
            bk = sb["known_only"]
            lines.append(
                f"  Stage 3a known birds only ({bk['n_total']} images): "
                f"det {100*bk['det_top1_acc_all']:.2f}% top-1 ({100*bk['det_top5_acc_all']:.2f}% top-5), "
                f"seg {100*bk['seg_top1_acc_all']:.2f}% top-1 ({100*bk['seg_top5_acc_all']:.2f}% top-5)"
            )
    if "stage3b_catdog_recognition" in summary:
        sp = summary["stage3b_catdog_recognition"]
        pa = sp["all"]
        ca = f"{100*pa['cat_seg_acc_all']:.2f}%" if pa["cat_seg_acc_all"] is not None else "n/a"
        da = f"{100*pa['dog_seg_acc_all']:.2f}%" if pa["dog_seg_acc_all"] is not None else "n/a"
        lines.append(f"  Stage 3b (cats & dogs): {100*pa['catdog_seg_acc_all']:.2f}% (cat: {ca}, dog: {da})")
        if sp["known_only"]:
            pk = sp["known_only"]
            ck = f"{100*pk['cat_seg_acc_all']:.2f}%" if pk["cat_seg_acc_all"] is not None else "n/a"
            dk = f"{100*pk['dog_seg_acc_all']:.2f}%" if pk["dog_seg_acc_all"] is not None else "n/a"
            lines.append(f"  Stage 3b known pets only ({pk['n_total']} images): {100*pk['catdog_seg_acc_all']:.2f}% (cat: {ck}, dog: {dk})")
    if "end_to_end" in summary:
        ed = summary["end_to_end"]["bird_det_pipeline"]
        es = summary["end_to_end"]["bird_seg_pipeline"]
        lines.append("")
        lines.append(f"  End-to-end (bird=det): {100*ed['overall_exact_acc']:.2f}% ({ed['overall_correct']}/{ed['overall_total']})")
        lines.append(f"  End-to-end (bird=seg): {100*es['overall_exact_acc']:.2f}% ({es['overall_correct']}/{es['overall_total']})")
        b2_parts.append(f"E2E Det: {100*ed['overall_exact_acc']:.2f}% ({ed['overall_correct']}/{ed['overall_total']})")
        b2_parts.append(f"E2E Seg: {100*es['overall_exact_acc']:.2f}% ({es['overall_correct']}/{es['overall_total']})")
        if "end_to_end_known_only" in summary:
            edk = summary["end_to_end_known_only"]["bird_det_pipeline"]
            esk = summary["end_to_end_known_only"]["bird_seg_pipeline"]
            lines.append(
                f"  Known classes only (bird=det): {100*edk['overall_exact_acc']:.2f}% ({edk['overall_correct']}/{edk['overall_total']})"
            )
            lines.append(
                f"  Known classes only (bird=seg): {100*esk['overall_exact_acc']:.2f}% ({esk['overall_correct']}/{esk['overall_total']})"
            )
            b2_parts.append(f"Known Det: {100*edk['overall_exact_acc']:.2f}%")
            b2_parts.append(f"Known Seg: {100*esk['overall_exact_acc']:.2f}%")
    if unseen_counts:
        listed = ", ".join(f"{k} ({v})" for k, v in sorted(unseen_counts.items()))
        lines.append(f"  Unseen classes ({sum(unseen_counts.values())} images): {listed}")
    if out_json is not None:
        lines.append(f"  Saved: {out_json}")
    report_text = "\n".join(lines)
    banner_lines = []
    if b1_parts:
        banner_lines.append(" | ".join(b1_parts))
    if b2_parts:
        banner_lines.append(" | ".join(b2_parts))
    return report_text, "\n".join(banner_lines)


# ==========================================================================
# Part 1: Integrated Test Pipeline (Streaming, Low-RAM, Separate Bird Methods)
# ==========================================================================
def part1_pipeline(
    models_dir, test_dir, out_dir,
    use_seg_ensemble=True, seg_scales=(512, 640),
    seg_batch_size=2, seg_chunk_size=32,
    yolo_imgsz=768, yolo_tta=True, yolo_batch_size=4, det_min_conf=0.25,
    bird_batch_size=64,
    catdog_views=CATDOG_DEFAULT_VIEWS, catdog_batch_size=4,
    bird_method="seg", workers=4, evaluate_gt=True,
):
    out_dir = Path(out_dir) / "pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1_path = find_model(models_dir, "stage1_classifier.pt")
    unetpp_path = find_model(models_dir, "segmentation_unetpp_effv2m.pt")
    segformer_path = ensure_segformer(models_dir) if use_seg_ensemble else None
    yolo_path = find_model(models_dir, "bird_detector_yolo.pt")
    bird_crop_path = find_model(models_dir, "bird_resnet12_crop_all.pt", "bird_resnet12_crop_base.pt")
    bird_seg_path = find_model(models_dir, "bird_resnet12_seg_all.pt", "bird_resnet12_seg_base.pt")
    catdog_seg_paths = find_catdog_checkpoints(models_dir, "seg")

    required = {
        "stage1_classifier.pt": stage1_path,
        "segmentation_unetpp_effv2m.pt": unetpp_path,
        "bird_detector_yolo.pt": yolo_path,
        "bird_resnet12_crop_all.pt": bird_crop_path,
        "bird_resnet12_seg_all.pt": bird_seg_path,
        "catdog_seg_*.pt": catdog_seg_paths[0] if catdog_seg_paths else None,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise FileNotFoundError(f"Missing required model(s) under {models_dir}: {missing}")

    df_in, layout_mode = discover_test_inputs(test_dir)
    if layout_mode != "structured_dataset" and not df_in.empty and not df_in["has_subclass_gt"].any():
        kb_ck = torch.load(bird_crop_path, map_location="cpu", weights_only=False)
        known_birds = list(kb_ck.get("proto_classes", []))
        del kb_ck
        cd_cls, cd_sp = _load_catdog_classes(catdog_seg_paths[0])
        known_pets = list(zip(cd_cls, cd_sp)) if (cd_cls and cd_sp) else None
        df_in, layout_mode = discover_test_inputs(test_dir, known_birds=known_birds, known_pets=known_pets)

    image_paths = df_in["path"].tolist()
    log(f"Part 1: {len(image_paths)} images in {test_dir}", flush=True)
    gt_sp = int(df_in["has_species_gt"].sum()) if evaluate_gt else 0
    gt_sub = int(df_in["has_subclass_gt"].sum()) if evaluate_gt else 0
    gt_mask = int(df_in["has_mask_gt"].sum()) if evaluate_gt else 0
    gt_bbox = int(df_in["has_bbox_gt"].sum()) if evaluate_gt else 0
    if evaluate_gt and (gt_sp or gt_sub or gt_mask or gt_bbox):
        log(
            f"  Ground truth found: species={gt_sp}, subclasses={gt_sub}, "
            f"masks={gt_mask}, bboxes={gt_bbox}",
            flush=True,
        )
    log(f"  Settings: seg_batch={seg_batch_size}, chunk={seg_chunk_size}, yolo_batch={yolo_batch_size}, catdog_batch={catdog_batch_size}, workers={workers}, bird_method={bird_method}", flush=True)
    if not image_paths:
        log(f"  No images found. Place test images in: {test_dir}", flush=True)
        return []

    reset_peak_vram()
    t_total = time.time()

    # Stage 1: bird / cat / dog
    t0 = time.time()
    species_list, sp_confs = run_stage1_from_paths(stage1_path, image_paths, batch_size=64, workers=workers)
    log(f"  [Stage 1] ConvNeXt-Tiny done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    # Stage 2a: 4-class segmentation (streams chunks + saves masks immediately + lossless PNG bytes)
    t0 = time.time()
    gt_mask_paths = df_in["mask_path"].tolist() if gt_mask > 0 else None
    gt_species = df_in["species"].tolist() if gt_mask > 0 else None
    encoded_maps, seg_metrics, per_img_seg = run_segmentation_chunked(
        unetpp_path, segformer_path, image_paths, save_dir=out_dir,
        gt_mask_paths=gt_mask_paths, gt_species=gt_species,
        scales=seg_scales, batch_size=seg_batch_size, chunk_size=seg_chunk_size, workers=workers,
    )
    seg_label = "UNet++ + SegFormer-B2" if segformer_path else "UNet++ only"
    log(f"  [Stage 2a] {seg_label} done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    bird_idx = [i for i, s in enumerate(species_list) if s == "bird"]
    pet_idx = [i for i, s in enumerate(species_list) if s != "bird"]
    records = [
        {"image": Path(p).name, "path": rp, "species": s, "species_conf": round(c, 4)}
        for p, rp, s, c in zip(image_paths, df_in["rel_path"].tolist(), species_list, sp_confs)
    ]
    dets_by_idx = {}
    bird_top5_by_idx = {}
    bird_classes = None
    catdog_classes = None

    # Stage 2b + 3a: Birds (strictly separate det & seg methods — NO ensembling)
    if bird_idx:
        bird_paths = [image_paths[i] for i in bird_idx]
        bird_enc_maps = [encoded_maps[i] for i in bird_idx]

        t0 = time.time()
        dets = run_bird_detection_from_paths(
            yolo_path, bird_paths, imgsz=yolo_imgsz, conf=0.01,
            augment=yolo_tta, batch_size=yolo_batch_size, workers=workers,
        )
        dets_by_idx = {idx: dets[k] for k, idx in enumerate(bird_idx)}
        log(f"  [Stage 2b] YOLO26x ({len(bird_idx)} birds) done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

        t0 = time.time()
        e_crop, ck_crop = embed_birds_from_paths(
            bird_crop_path, bird_paths, mode="crop", boxes=dets,
            det_min_conf=det_min_conf, batch_size=bird_batch_size, tta=True, workers=workers,
        )
        e_seg, ck_seg = embed_birds_from_paths(
            bird_seg_path, bird_paths, mode="seg", encoded_maps=bird_enc_maps,
            batch_size=bird_batch_size, tta=True, workers=workers,
        )
        s_det = bird_scores(e_crop, ck_crop)
        s_seg = bird_scores(e_seg, ck_seg)
        bird_classes = ck_crop["proto_classes"]
        bird_classes_lower = [c.lower() for c in bird_classes]
        t5_det = s_det.topk(min(5, len(bird_classes)), dim=1).indices.numpy()
        t5_seg = s_seg.topk(min(5, len(bird_classes)), dim=1).indices.numpy()
        log(f"  [Stage 3a] ResNet-12 crop & seg (separate, not ensembled; {len(bird_idx)} birds) done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

        for k, idx in enumerate(bird_idx):
            p = Path(image_paths[idx])
            det = dets[k]
            sub_det = bird_classes[int(t5_det[k, 0])]
            sub_seg = bird_classes[int(t5_seg[k, 0])]
            sub_primary = sub_seg if bird_method == "seg" else sub_det
            records[idx].update(
                subclass=sub_primary,
                subclass_detection=sub_det,
                subclass_segmentation=sub_seg,
                sim_detection=round(float(s_det[k].max()), 4),
                sim_segmentation=round(float(s_seg[k].max()), 4),
                det_conf=round(det[4], 4) if det is not None else 0.0,
            )
            if evaluate_gt and df_in.iloc[idx]["has_subclass_gt"] and df_in.iloc[idx]["species"] == "bird":
                t_sub_l = df_in.iloc[idx]["subclass"].lower()
                bird_top5_by_idx[idx] = (
                    t_sub_l in [bird_classes_lower[j] for j in t5_det[k]],
                    t_sub_l in [bird_classes_lower[j] for j in t5_seg[k]],
                )
            vis = load_rgb(p)
            d = ImageDraw.Draw(vis)
            if det is not None:
                d.rectangle(det[:4], outline=(255, 0, 0), width=max(2, vis.width // 150))
                d.text((det[0] + 4, max(0, det[1] - 14)), f"bird {det[4]:.2f} | {sub_det}", fill=(255, 0, 0))
            else:
                d.text((5, 5), "no bird detected", fill=(255, 0, 0))
            vis.save(out_dir / f"{p.stem}_detection.jpg", quality=95)
            lines = ["bird", sub_primary, f"detection_based: {sub_det}", f"segmentation_based: {sub_seg}"]
            (out_dir / f"{p.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        del bird_enc_maps, e_crop, e_seg, s_det, s_seg

    # Stage 3b: Cats & Dogs
    if pet_idx:
        pet_paths = [image_paths[i] for i in pet_idx]
        pet_species = [species_list[i] for i in pet_idx]
        pet_enc_maps = [encoded_maps[i] for i in pet_idx]
        t0 = time.time()
        pet_preds, pet_confs, catdog_classes, _ = run_catdog_ensemble_from_paths(
            catdog_seg_paths, pet_paths, pet_species, pet_enc_maps,
            views=catdog_views, batch_size=catdog_batch_size, workers=workers,
        )
        log(
            f"  [Stage 3b] FineGrainedBreedNet x{len(catdog_seg_paths)} ({len(pet_idx)} pets) "
            f"done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB",
            flush=True,
        )
        for idx, pred, conf in zip(pet_idx, pet_preds, pet_confs):
            p = Path(image_paths[idx])
            sp = species_list[idx]
            records[idx].update(subclass=pred, subclass_conf=round(conf, 4))
            (out_dir / f"{p.stem}.txt").write_text(f"{sp}\n{pred}\n", encoding="utf-8")
        del pet_enc_maps

    del encoded_maps
    gc.collect()

    # Ensure known class lists are available for GT evaluation even if one branch had 0 routed images
    if evaluate_gt:
        if bird_classes is None and ((df_in["species"] == "bird") & df_in["has_subclass_gt"]).any():
            ck_tmp = torch.load(bird_crop_path, map_location="cpu", weights_only=False)
            bird_classes = list(ck_tmp.get("proto_classes", [])) or None
            del ck_tmp
        if catdog_classes is None and (df_in["species"].isin(["cat", "dog"]) & df_in["has_subclass_gt"]).any():
            catdog_classes, _ = _load_catdog_classes(catdog_seg_paths[0] if catdog_seg_paths else None)

        _, report_text, banner_text = evaluate_part1_outputs(
            df_in, layout_mode, records, seg_metrics, per_img_seg,
            dets_by_idx, bird_top5_by_idx, bird_classes, catdog_classes,
            det_min_conf, out_dir, bird_method,
        )
    else:
        report_text, banner_text = "", ""

    elapsed = time.time() - t_total
    df_out = pd.DataFrame(records).rename(columns={
        "species": "parent",
        "species_conf": "parent_conf",
        "subclass": "species",
        "subclass_conf": "species_conf",
        "subclass_detection": "species_detection",
        "subclass_segmentation": "species_segmentation",
    })
    df_out.to_csv(out_dir / "predictions.csv", index=False)

    pred_lines = []
    for i, r in enumerate(records, 1):
        if r["species"] == "bird":
            line = (
                f"  [{i}/{len(records)}] {r['image']} -> parent: bird (conf={r['species_conf']:.4f}) | "
                f"species: {r['subclass']}  "
                f"[det: {r['subclass_detection']} (sim={r['sim_detection']:.4f}) | "
                f"seg: {r['subclass_segmentation']} (sim={r['sim_segmentation']:.4f})]"
            )
        else:
            line = (
                f"  [{i}/{len(records)}] {r['image']} -> parent: {r['species']} (conf={r['species_conf']:.4f}) | "
                f"species: {r['subclass']} (conf={r['subclass_conf']:.4f})"
            )
        pred_lines.append(line)

    (out_dir / "predictions.txt").write_text("\n".join(line.strip() for line in pred_lines) + "\n", encoding="utf-8")
    for r in records:
        print(f"{r['image']}: {r['species']} - {r['subclass']}", flush=True)

    # Save summary grid (up to 12 images)
    n = min(len(records), 12)
    src = {r["path"]: p for p, r in zip(image_paths, records)}
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.4 * n), squeeze=False)
    for row, r in zip(axes, records[:n]):
        stem = Path(r["image"]).stem
        row[0].imshow(load_rgb(src[r["path"]]))
        title = f"{r['species']} -> {r['subclass']}"
        if r.get("true_subclass"):
            title += f"\ntrue: {r['true_subclass']}"
        row[0].set_title(title, fontsize=9)
        det_img = out_dir / f"{stem}_detection.jpg"
        if det_img.exists():
            row[1].imshow(plt.imread(det_img))
            row[1].set_title(f"detection: {r.get('subclass_detection', '')}", fontsize=9)
        row[2].imshow(plt.imread(out_dir / f"{stem}_segmentation.png"))
        row[2].set_title("segmentation mask", fontsize=9)
        for a in row:
            a.axis("off")
    if banner_text:
        fig.suptitle(banner_text, fontsize=10, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        plt.tight_layout()
    plt.savefig(out_dir / "summary.png", dpi=90)
    plt.close()

    if report_text:
        log("\n" + report_text + "\n", flush=True)
    log(f"  Total: {elapsed:.1f}s ({1000 * elapsed / len(records):.0f} ms/img) | peak VRAM {peak_vram_mb():.0f} MB | outputs -> {out_dir}", flush=True)
    return records


# ==========================================================================
# Part 2: Unseen Bird Anchor Matching (Separate det & seg, NO ensembling)
# ==========================================================================
def resolve_unseen_thresholds(models_dir, override=None):
    if override is not None:
        t = float(override)
        return {"crop": t, "seg": t}, "override"
    matcher_path = find_model(models_dir, "unseen_matcher.json")
    if matcher_path is not None:
        data = json.load(open(matcher_path, encoding="utf-8"))
        if "thresholds" in data and "crop" in data["thresholds"] and "seg" in data["thresholds"]:
            return {"crop": float(data["thresholds"]["crop"]), "seg": float(data["thresholds"]["seg"])}, "unseen_matcher.json"
    thr_path = find_model(models_dir, "bird_resnet12_thresholds.json")
    if thr_path is not None:
        data = json.load(open(thr_path, encoding="utf-8"))
        return {
            "crop": float(data.get("crop", {}).get("threshold", 0.365)),
            "seg": float(data.get("seg", {}).get("threshold", 0.380)),
        }, "bird_resnet12_thresholds.json"
    return {"crop": 0.365, "seg": 0.380}, "default"


def _save_unseen_result(
    method_label, anchor, vis_a_png, e_a, items, vis_g_pngs, e_g, threshold, out_dir,
    name_override=None, quiet=False, section_label="similarity per category", return_ranking=False,
):
    sims = (e_g @ e_a).numpy()
    table = pd.DataFrame({
        "image": [Path(p).name for p, _ in items],
        "category": [c for _, c in items],
        "similarity": sims.round(4),
    })
    per_cat = table.groupby("category").similarity.mean().sort_values(ascending=False)
    best_cat, best_sim = per_cat.index[0], float(per_cat.iloc[0])
    margin = (best_sim - float(per_cat.iloc[1])) if len(per_cat) >= 2 else None
    decision = best_cat if best_sim >= threshold else "no match"
    base_name = name_override or f"{Path(anchor).stem}_{method_label}"
    lines = [
        f"method: {method_label}",
        f"anchor: {Path(anchor).name}",
        f"result: {decision}",
        f"best similarity: {best_sim:.4f} ('{best_cat}') | threshold {threshold:.4f}",
        "",
        f"{section_label}:",
    ] + [f"  {c}: {s:.4f}" for c, s in per_cat.items()]
    (Path(out_dir) / f"{base_name}_result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not quiet:
        print("\n".join(lines), flush=True)

    order = np.argsort(-sims)
    n = len(order) + 1
    ncols = min(n, 6)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.4 * nrows), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    axes[0, 0].imshow(decode_pil_png(vis_a_png))
    anchor_title = (
        f"ANCHOR [{method_label}]\n-> no match\n(closest: {best_cat})"
        if decision == "no match"
        else f"ANCHOR [{method_label}]\n-> {decision}"
    )
    axes[0, 0].set_title(anchor_title, fontsize=9, fontweight="bold")
    for k, j in enumerate(order, start=1):
        a = axes.ravel()[k]
        a.imshow(decode_pil_png(vis_g_pngs[j]))
        color = "green" if (decision != "no match" and items[j][1] == best_cat) else "black"
        a.set_title(f"{items[j][1][:22]}\ncos {sims[j]:.3f}", fontsize=8, color=color)
    plt.tight_layout()
    plt.savefig(Path(out_dir) / f"{base_name}_result.png", dpi=90)
    plt.close()
    ranking = [(str(c), float(s)) for c, s in per_cat.items()]
    if return_ranking:
        return decision, best_cat, best_sim, margin, ranking
    return decision, best_cat, best_sim, margin


def _discover_anchor_items(anchor_dir):
    """Return list of (path, true_category_or_None) from anchor_dir."""
    adir = Path(anchor_dir)
    if not adir.is_dir():
        return []
    subdirs = sorted(d for d in adir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if subdirs:
        return [(p, d.name) for d in subdirs for p in list_images(d)]
    return [(p, None) for p in list_images(adir)]


def _resolve_unseen_birds_dir(folder):
    """Accept a folder of species subfolders, or auto-resolve <dir>/Birds/images."""
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"Unseen-bird eval folder not found: {p}")
    sub_map = _dir_map(p)
    if "birds" in sub_map:
        b_map = _dir_map(sub_map["birds"])
        if "images" in b_map:
            return b_map["images"]
    if "images" in sub_map:
        img_subs = [d for d in sub_map["images"].iterdir() if d.is_dir()]
        if img_subs:
            return sub_map["images"]
    return p


def _episodic_match_eval(emb, labels, k_shot, n_way=5, n_episodes=2000, seed=42):
    """Closed-set N-way k-shot episodic accuracy + per-species accuracy using mean cosine prototypes."""
    rng = np.random.RandomState(seed)
    classes = sorted(np.unique(labels))
    by_c = {c: np.where(labels == c)[0] for c in classes}
    by_c = {c: v for c, v in by_c.items() if len(v) >= k_shot + 1}
    if len(by_c) < 2:
        return None, {}
    avail = sorted(by_c.keys())
    nw = min(n_way, len(avail))
    correct_total, count_total = 0, 0
    per_cls_ok = {c: 0 for c in avail}
    per_cls_n = {c: 0 for c in avail}
    for _ in range(n_episodes):
        ep_cls = rng.choice(avail, nw, replace=False)
        sup_protos, qry_embs, qry_y = [], [], []
        for j, c in enumerate(ep_cls):
            idx = rng.permutation(by_c[c])
            nq = min(15, len(idx) - k_shot)
            sup_protos.append(F.normalize(emb[idx[:k_shot]].mean(0), dim=-1))
            qry_embs.append(emb[idx[k_shot:k_shot + nq]])
            qry_y.extend([j] * nq)
        proto_mat = torch.stack(sup_protos)
        preds = (torch.cat(qry_embs) @ proto_mat.t()).argmax(1).numpy()
        qy = np.array(qry_y)
        hits = (preds == qy)
        correct_total += int(hits.sum())
        count_total += len(hits)
        for j, c in enumerate(ep_cls):
            mask = (qy == j)
            per_cls_ok[c] += int(hits[mask].sum())
            per_cls_n[c] += int(mask.sum())
    per_cls_acc = {c: round(per_cls_ok[c] / per_cls_n[c], 6) for c in avail if per_cls_n[c] > 0}
    return float(correct_total / count_total), per_cls_acc


def _simulate_open_set_trials(emb, labels, gallery_size, k_gal, threshold, n_trials=3000, seed=42):
    """Open-set anchor vs gallery match / no-match simulation matching part2_unseen_birds scoring.

    Each gallery category is scored by mean cosine similarity across its k_gal images.
    """
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(seed)
    classes = np.array(sorted(np.unique(labels)))
    by_c = {c: np.where(labels == c)[0] for c in classes}
    eligible = np.array([c for c in classes if len(by_c[c]) >= max(2, k_gal + 1)])
    if len(eligible) < 2:
        return None
    G = min(int(gallery_size), len(eligible) - 1)
    max_sims = np.empty(n_trials, dtype=np.float64)
    has_match = np.zeros(n_trials, dtype=bool)
    argmax_ok = np.zeros(n_trials, dtype=bool)

    for t in range(n_trials):
        anchor_c = rng.choice(eligible)
        others = rng.choice(eligible[eligible != anchor_c], G, replace=False)
        match = (t % 2 == 0)
        if match:
            pool = rng.choice(by_c[anchor_c], k_gal + 1, replace=False)
            a_idx = pool[0]
            cat_embs = [emb[pool[1:1 + k_gal]]]
            for oc in others[:G - 1]:
                o_idx = rng.choice(by_c[oc], k_gal, replace=False)
                cat_embs.append(emb[o_idx])
        else:
            a_idx = rng.choice(by_c[anchor_c])
            cat_embs = [emb[rng.choice(by_c[oc], k_gal, replace=False)] for oc in others[:G]]

        ea = emb[a_idx]
        scores = np.array([float((ce @ ea).mean()) for ce in cat_embs], dtype=np.float64)
        best_j = int(scores.argmax())
        max_sims[t] = scores[best_j]
        has_match[t] = match
        argmax_ok[t] = match and (best_j == 0)

    def _acc_at(thr):
        return float(np.mean(np.where(has_match, argmax_ok & (max_sims >= thr), max_sims < thr)))

    grid = np.linspace(0.0, 1.0, 401)
    grid_accs = [_acc_at(float(g)) for g in grid]
    best_i = int(np.argmax(grid_accs))
    roc = float(roc_auc_score(has_match.astype(np.int32), max_sims))

    return {
        "gallery_categories": G,
        "k_gal": k_gal,
        "n_trials": n_trials,
        "threshold": float(threshold),
        "decision_acc_at_thr": round(_acc_at(threshold), 6),
        "match_present_acc_at_thr": round(float((argmax_ok[has_match] & (max_sims[has_match] >= threshold)).mean()), 6),
        "closed_set_top1_when_present": round(float(argmax_ok[has_match].mean()), 6),
        "no_match_acc_when_absent": round(float((max_sims[~has_match] < threshold).mean()), 6),
        "roc_auc": round(roc, 6),
        "oracle_best_thr": round(float(grid[best_i]), 4),
        "oracle_best_acc": round(float(grid_accs[best_i]), 6),
        "mean_sim_match_present": round(float(max_sims[has_match].mean()), 6),
        "mean_sim_match_absent": round(float(max_sims[~has_match].mean()), 6),
    }


def _pairwise_sim_stats(emb, labels):
    sim = (emb @ emb.t()).numpy()
    n = len(labels)
    iu, ju = np.triu_indices(n, k=1)
    same = (labels[iu] == labels[ju])
    return {
        "same_species_mean": round(float(sim[iu[same], ju[same]].mean()), 6) if same.any() else None,
        "diff_species_mean": round(float(sim[iu[~same], ju[~same]].mean()), 6) if (~same).any() else None,
        "separation_gap": round(float(sim[iu[same], ju[same]].mean() - sim[iu[~same], ju[~same]].mean()), 6)
        if (same.any() and (~same).any()) else None,
    }


def _compute_unseen_benchmark(
    e_crop, e_seg, labels, thresholds, thr_src, crop_name, seg_name,
    source_label, out_dir, species_tag="unseen", skipped_known=0,
    gallery_size=5, n_trials=3000, elapsed_s=None, include_known=False,
    has_demos=False,
):
    """Compute closed-set episodic + open-set Anchor/Gallery metrics for det & seg separately, save JSON/TXT, return (summary, report_text)."""
    labels = np.asarray(labels)
    classes = np.array(sorted(np.unique(labels)))
    cls_counts = {str(c): int((labels == c).sum()) for c in classes}
    n_way = min(5, len(classes))
    eff_G = min(int(gallery_size), len(classes) - 1)
    summary = {
        "eval_dir": str(source_label),
        "include_known": bool(include_known),
        "n_images": len(labels),
        "n_species": len(classes),
        "species_counts": cls_counts,
        "skipped_known_species": int(skipped_known),
        "embedders": {"det": crop_name, "seg": seg_name},
        "thresholds": thresholds,
        "threshold_source": thr_src,
        "n_way": n_way,
        "gallery_categories": eff_G,
        "n_trials": n_trials,
        "ensembled": False,
        "methods": {},
    }
    if elapsed_s is not None:
        summary["total_time_s"] = round(elapsed_s, 2)
        summary["peak_vram_mb"] = round(peak_vram_mb(), 1)

    for m_label, emb, thr in (("det", e_crop, thresholds["crop"]), ("seg", e_seg, thresholds["seg"])):
        episodic = {}
        per_sp = {}
        for k_shot in (1, 5, 10):
            acc_k, pc_k = _episodic_match_eval(emb, labels, k_shot=k_shot, n_way=n_way, n_episodes=2000, seed=42)
            if acc_k is not None:
                episodic[f"{n_way}way_{k_shot}shot"] = round(acc_k, 6)
                if k_shot in (1, 5):
                    per_sp[f"{k_shot}shot"] = pc_k
        open_set = {}
        for k_gal in (1, 5):
            res_g = _simulate_open_set_trials(emb, labels, gallery_size=eff_G, k_gal=k_gal, threshold=thr, n_trials=n_trials, seed=42)
            if res_g is not None:
                open_set[f"k_gal={k_gal}"] = res_g
        summary["methods"][m_label] = {
            "threshold": thr,
            "episodic_closed_set": episodic,
            "per_species_episodic": per_sp,
            "open_set_anchor_gallery": open_set,
            "pairwise_cosine_similarity": _pairwise_sim_stats(emb, labels),
        }

    out_dir = Path(out_dir)
    out_json = out_dir / "unseen_eval_summary.json"
    out_txt = out_dir / "unseen_eval_summary.txt"

    # Build a short, plain-text summary for CMD (full metrics remain in JSON)
    pick_key = "k_gal=5" if "k_gal=5" in summary["methods"]["det"]["open_set_anchor_gallery"] else (
        "k_gal=1" if "k_gal=1" in summary["methods"]["det"]["open_set_anchor_gallery"] else None
    )
    rep = [f"Gallery match / no-match test ({len(classes)} species, {len(labels)} images):"]
    if pick_key is not None:
        nt = summary["methods"]["det"]["open_set_anchor_gallery"][pick_key]["n_trials"]
        rep[0] = f"Gallery match / no-match test ({len(classes)} species, {len(labels)} images, {nt} trials):"
        for m_label, disp in (("det", "det"), ("seg", "seg")):
            os_res = summary["methods"][m_label]["open_set_anchor_gallery"][pick_key]
            rep.append(
                f"  {disp}: {100*os_res['decision_acc_at_thr']:.1f}% overall "
                f"(match: {100*os_res['match_present_acc_at_thr']:.1f}%, "
                f"no-match: {100*os_res['no_match_acc_when_absent']:.1f}%)"
            )
    else:
        for m_label, disp in (("det", "det"), ("seg", "seg")):
            ep = summary["methods"][m_label]["episodic_closed_set"]
            if ep:
                first_k, first_v = next(iter(ep.items()))
                rep.append(f"  {disp}: {100*first_v:.1f}% ({first_k})")

    if has_demos:
        det_sp = summary["methods"]["det"]["per_species_episodic"]
        seg_sp = summary["methods"]["seg"]["per_species_episodic"]
        sp_key = "5shot" if ("5shot" in det_sp and "5shot" in seg_sp) else ("1shot" if ("1shot" in det_sp and "1shot" in seg_sp) else None)
        if sp_key is not None:
            rep.append("")
            rep.append("Per-species accuracy:")
            for c in classes:
                sc = str(c)
                rep.append(f"  {sc}: det {100*det_sp[sp_key].get(sc, 0.0):.1f}%, seg {100*seg_sp[sp_key].get(sc, 0.0):.1f}%")
    rep.append("")
    rep.append(f"Saved: {out_json}")
    report_text = "\n".join(rep)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_txt.write_text(report_text + "\n", encoding="utf-8")
    return summary, report_text


def part2_unseen_birds(
    models_dir, anchor_dir, gallery_dir, out_dir,
    gallery_size=5, n_trials=3000,
    use_seg_ensemble=True, seg_scales=(512, 640),
    seg_batch_size=2, seg_chunk_size=32,
    yolo_imgsz=768, yolo_tta=True, yolo_batch_size=4, det_min_conf=0.10,
    bird_batch_size=64, threshold_override=None, use_base=False, workers=4,
):
    out_base = Path(out_dir)
    out_dir = out_base / "unseen_birds"
    out_dir.mkdir(parents=True, exist_ok=True)
    anchor_items = _discover_anchor_items(anchor_dir)
    anchors = [p for p, _ in anchor_items]
    gdir = Path(gallery_dir)
    g_root = _resolve_unseen_birds_dir(gdir) if gdir.is_dir() else gdir
    subdirs = sorted(d for d in g_root.iterdir() if d.is_dir() and not d.name.startswith(".")) if g_root.is_dir() else []
    items = (
        [(p, d.name) for d in subdirs for p in list_images(d)]
        if subdirs
        else [(p, p.stem) for p in list_images(g_root)]
    )

    # Case A: empty anchor_dir + multi-species gallery_dir (>=2 classes with >=2 images each) -> auto-benchmark
    eligible_gal_cats = {}
    if subdirs:
        for _, c in items:
            eligible_gal_cats[c] = eligible_gal_cats.get(c, 0) + 1
    can_benchmark_gal = sum(1 for v in eligible_gal_cats.values() if v >= 2) >= 2

    if not anchors and can_benchmark_gal:
        log(f"Part 2: no anchors found, running gallery test on {g_root}", flush=True)
        return part2_eval_unseen_folder(
            models_dir, g_root, out_base,
            include_known=True, gallery_size=gallery_size, n_trials=n_trials,
            use_seg_ensemble=use_seg_ensemble, seg_scales=seg_scales,
            seg_batch_size=seg_batch_size, seg_chunk_size=seg_chunk_size,
            yolo_imgsz=yolo_imgsz, yolo_tta=yolo_tta, yolo_batch_size=yolo_batch_size, det_min_conf=det_min_conf,
            bird_batch_size=bird_batch_size, threshold_override=threshold_override, use_base=use_base, workers=workers,
        )

    has_anchor_gt = any(gt is not None for _, gt in anchor_items)
    log(f"Part 2: {len(anchors)} anchors, {len(items)} gallery images", flush=True)
    if has_anchor_gt:
        log(f"  Detected anchor ground-truth subfolders for {sum(1 for _, gt in anchor_items if gt)} anchor(s)", flush=True)
    if not anchors or not items:
        log(f"  Place anchor image(s) in {anchor_dir} and gallery images in {gallery_dir}", flush=True)
        return

    unetpp_path = find_model(models_dir, "segmentation_unetpp_effv2m.pt")
    segformer_path = ensure_segformer(models_dir) if use_seg_ensemble else None
    yolo_path = find_model(models_dir, "bird_detector_yolo.pt")
    if use_base:
        crop_model_path = find_model(models_dir, "bird_resnet12_crop_base.pt", "bird_resnet12_crop_all.pt")
        seg_model_path = find_model(models_dir, "bird_resnet12_seg_base.pt", "bird_resnet12_seg_all.pt")
    else:
        crop_model_path = find_model(models_dir, "bird_resnet12_crop_all.pt", "bird_resnet12_crop_base.pt")
        seg_model_path = find_model(models_dir, "bird_resnet12_seg_all.pt", "bird_resnet12_seg_base.pt")
    for name, p in [
        ("segmentation_unetpp_effv2m.pt", unetpp_path),
        ("bird_detector_yolo.pt", yolo_path),
        ("bird_resnet12_crop_*.pt", crop_model_path),
        ("bird_resnet12_seg_*.pt", seg_model_path),
    ]:
        if p is None:
            raise FileNotFoundError(f"Missing required model '{name}' under {models_dir}")
    log(f"  Bird embedders: det={crop_model_path.name} | seg={seg_model_path.name}", flush=True)

    thresholds, thr_src = resolve_unseen_thresholds(models_dir, override=threshold_override)
    log(f"  Thresholds (source: {thr_src}) -> det/crop: {thresholds['crop']:.4f} | seg: {thresholds['seg']:.4f}", flush=True)

    reset_peak_vram()
    t0 = time.time()
    all_paths = [str(p) for p, _ in items] + [str(a) for a in anchors]
    boxes = run_bird_detection_from_paths(
        yolo_path, all_paths, imgsz=yolo_imgsz, conf=0.01,
        augment=yolo_tta, batch_size=yolo_batch_size, workers=workers,
    )
    encoded_maps, _, _ = run_segmentation_chunked(
        unetpp_path, segformer_path, all_paths, save_dir=None,
        scales=seg_scales, batch_size=seg_batch_size, chunk_size=seg_chunk_size, workers=workers,
    )
    e_crop, _, crop_pngs = embed_birds_from_paths(
        crop_model_path, all_paths, mode="crop", boxes=boxes,
        det_min_conf=det_min_conf, batch_size=bird_batch_size, tta=True, workers=workers, return_vis_pngs=True,
    )
    e_seg, _, seg_pngs = embed_birds_from_paths(
        seg_model_path, all_paths, mode="seg", encoded_maps=encoded_maps,
        batch_size=bird_batch_size, tta=True, workers=workers, return_vis_pngs=True,
    )
    embed_elapsed = time.time() - t0
    log(f"  Embedded {len(all_paths)} images (det & seg separately) in {embed_elapsed:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    ng = len(items)
    gal_cats_lower = {c.lower(): c for _, c in items}
    eval_records = {"det": [], "seg": []}
    row_summaries = []
    for k, (anchor, true_cat) in enumerate(anchor_items):
        d_det, b_det, s_det, _ = _save_unseen_result("det", anchor, crop_pngs[ng + k], e_crop[ng + k], items, crop_pngs[:ng], e_crop[:ng], thresholds["crop"], out_dir, quiet=True)
        d_seg, b_seg, s_seg, _ = _save_unseen_result("seg", anchor, seg_pngs[ng + k], e_seg[ng + k], items, seg_pngs[:ng], e_seg[:ng], thresholds["seg"], out_dir, quiet=True)
        ok_det = ok_seg = None
        if true_cat is not None:
            expected = gal_cats_lower.get(true_cat.lower(), "no match")
            ok_det = (d_det.lower() == expected.lower())
            ok_seg = (d_seg.lower() == expected.lower())
            eval_records["det"].append({"anchor": anchor.name, "true_category": true_cat, "expected": expected, "predicted": d_det, "best_cat": b_det, "best_sim": round(s_det, 4), "correct": ok_det})
            eval_records["seg"].append({"anchor": anchor.name, "true_category": true_cat, "expected": expected, "predicted": d_seg, "best_cat": b_seg, "best_sim": round(s_seg, 4), "correct": ok_seg})
        row_summaries.append({
            "anchor": anchor.name,
            "true": true_cat,
            "det": (d_det, s_det, ok_det),
            "seg": (d_seg, s_seg, ok_seg),
        })

    # Plain-text final summary (no decorative separator bars)
    out_lines = [
        "",
        f"Unseen bird matching ({len(row_summaries)} anchors, {len(gal_cats_lower)} gallery species):",
    ]
    for i, rs in enumerate(row_summaries[:25], 1):
        t_part = f" (true: {rs['true']})" if rs["true"] else ""
        det_tag = f" [{'ok' if rs['det'][2] else 'wrong'}]" if rs["det"][2] is not None else ""
        seg_tag = f" [{'ok' if rs['seg'][2] else 'wrong'}]" if rs["seg"][2] is not None else ""
        out_lines.append(f"  {i}. {rs['anchor']}{t_part}")
        out_lines.append(f"     det: {rs['det'][0]} ({rs['det'][1]:.2f}){det_tag}")
        out_lines.append(f"     seg: {rs['seg'][0]} ({rs['seg'][1]:.2f}){seg_tag}")
    if len(row_summaries) > 25:
        out_lines.append(f"  ... ({len(row_summaries) - 25} more anchors saved in {out_dir})")

    if has_anchor_gt:
        summary = {
            "n_anchors": len(anchor_items),
            "n_gallery_images": len(items),
            "n_gallery_categories": len(gal_cats_lower),
            "thresholds": thresholds,
            "threshold_source": thr_src,
            "embedders": {"det": crop_model_path.name, "seg": seg_model_path.name},
            "methods": {},
        }
        acc_lines = [f"Anchor accuracy ({len(anchor_items)} anchors):"]
        for m in ("det", "seg"):
            recs = eval_records[m]
            pres = [r for r in recs if r["expected"] != "no match"]
            abse = [r for r in recs if r["expected"] == "no match"]
            ov_ok = sum(1 for r in recs if r["correct"])
            pr_ok = sum(1 for r in pres if r["correct"])
            ab_ok = sum(1 for r in abse if r["correct"])
            summary["methods"][m] = {
                "overall_correct": ov_ok, "overall_total": len(recs), "overall_acc": round(ov_ok / len(recs), 6),
                "match_present_correct": pr_ok, "match_present_total": len(pres),
                "match_present_acc": round(pr_ok / len(pres), 6) if pres else None,
                "match_absent_correct": ab_ok, "match_absent_total": len(abse),
                "match_absent_acc": round(ab_ok / len(abse), 6) if abse else None,
                "results": recs,
            }
            line = f"  {m}: {100*ov_ok/len(recs):.1f}% ({ov_ok}/{len(recs)})"
            if pres and abse:
                line += f" (match: {pr_ok}/{len(pres)}, no-match: {ab_ok}/{len(abse)})"
            acc_lines.append(line)
        out_json = out_dir / "unseen_anchor_eval_summary.json"
        out_txt = out_dir / "unseen_anchor_eval_summary.txt"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        out_txt.write_text("\n".join(acc_lines) + "\n", encoding="utf-8")
        out_lines.append("")
        out_lines.extend(acc_lines)

    # Automatic gallery match / no-match test (zero extra GPU cost)
    if can_benchmark_gal:
        gal_labels = np.array([c for _, c in items])
        gal_summary, _ = _compute_unseen_benchmark(
            e_crop[:ng], e_seg[:ng], gal_labels, thresholds, thr_src,
            crop_model_path.name, seg_model_path.name,
            source_label=g_root, out_dir=out_dir, species_tag="gallery",
            gallery_size=gallery_size, n_trials=n_trials,
            include_known=True, has_demos=False,
        )
        pick_key = "k_gal=5" if "k_gal=5" in gal_summary["methods"]["det"]["open_set_anchor_gallery"] else (
            "k_gal=1" if "k_gal=1" in gal_summary["methods"]["det"]["open_set_anchor_gallery"] else None
        )
        if pick_key is not None:
            nt = gal_summary["methods"]["det"]["open_set_anchor_gallery"][pick_key]["n_trials"]
            out_lines.append("")
            out_lines.append(f"Gallery match / no-match test ({len(gal_cats_lower)} species, {len(items)} images, {nt} trials):")
            for m in ("det", "seg"):
                os_res = gal_summary["methods"][m]["open_set_anchor_gallery"][pick_key]
                out_lines.append(
                    f"  {m}: {100*os_res['decision_acc_at_thr']:.1f}% overall "
                    f"(match: {100*os_res['match_present_acc_at_thr']:.1f}%, "
                    f"no-match: {100*os_res['no_match_acc_when_absent']:.1f}%)"
                )

    out_lines.append("")
    out_lines.append(f"Outputs saved to: {out_dir}")
    log("\n".join(out_lines), flush=True)
    if not VERBOSE:
        for rs in row_summaries:
            print(f"{rs['anchor']}: {rs['seg'][0]}", flush=True)


def part2_eval_unseen_folder(
    models_dir, eval_dir, out_dir,
    include_known=False, gallery_size=5, n_trials=3000,
    use_seg_ensemble=True, seg_scales=(512, 640),
    seg_batch_size=2, seg_chunk_size=32,
    yolo_imgsz=768, yolo_tta=True, yolo_batch_size=4, det_min_conf=0.10,
    bird_batch_size=64, threshold_override=None, use_base=False, workers=4,
):
    """Quantitative Anchor + Gallery benchmark on a folder of unseen bird species subfolders."""
    out_dir = Path(out_dir) / "unseen_birds"
    out_dir.mkdir(parents=True, exist_ok=True)
    birds_root = _resolve_unseen_birds_dir(eval_dir)

    unetpp_path = find_model(models_dir, "segmentation_unetpp_effv2m.pt")
    segformer_path = ensure_segformer(models_dir) if use_seg_ensemble else None
    yolo_path = find_model(models_dir, "bird_detector_yolo.pt")
    if use_base:
        crop_model_path = find_model(models_dir, "bird_resnet12_crop_base.pt", "bird_resnet12_crop_all.pt")
        seg_model_path = find_model(models_dir, "bird_resnet12_seg_base.pt", "bird_resnet12_seg_all.pt")
    else:
        crop_model_path = find_model(models_dir, "bird_resnet12_crop_all.pt", "bird_resnet12_crop_base.pt")
        seg_model_path = find_model(models_dir, "bird_resnet12_seg_all.pt", "bird_resnet12_seg_base.pt")
    for name, p in [
        ("segmentation_unetpp_effv2m.pt", unetpp_path),
        ("bird_detector_yolo.pt", yolo_path),
        ("bird_resnet12_crop_*.pt", crop_model_path),
        ("bird_resnet12_seg_*.pt", seg_model_path),
    ]:
        if p is None:
            raise FileNotFoundError(f"Missing required model '{name}' under {models_dir}")

    ck_meta = torch.load(crop_model_path, map_location="cpu", weights_only=False)
    trained_classes = set(ck_meta.get("train_classes", ck_meta.get("proto_classes", [])))
    del ck_meta

    subdirs = sorted(d for d in birds_root.iterdir() if d.is_dir() and not d.name.startswith("."))
    pairs = []
    skipped_known = 0
    for d in subdirs:
        if (not include_known) and d.name in trained_classes:
            skipped_known += 1
            continue
        imgs = list_images(d)
        if len(imgs) >= 2:
            for p in imgs:
                pairs.append((str(p), d.name))

    if not pairs:
        raise ValueError(f"No eligible bird species subfolders (with >=2 images) found in {birds_root} (skipped_known={skipped_known})")

    paths = [p for p, _ in pairs]
    labels = np.array([c for _, c in pairs])
    classes = np.array(sorted(np.unique(labels)))
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 bird species for anchor+gallery eval, found {len(classes)}: {classes.tolist()}")

    thresholds, thr_src = resolve_unseen_thresholds(models_dir, override=threshold_override)
    cls_counts = {str(c): int((labels == c).sum()) for c in classes}
    log(
        f"Part 2 (gallery eval): {len(paths)} images, {len(classes)} {'all' if include_known else 'unseen'} species "
        f"(skipped {skipped_known} trained)",
        flush=True,
    )
    log(f"  Source dir: {birds_root}", flush=True)
    log(f"  Species counts: {cls_counts}", flush=True)
    log(f"  Embedders: det={crop_model_path.name} | seg={seg_model_path.name}", flush=True)
    log(f"  Thresholds ({thr_src}): det/crop={thresholds['crop']:.4f} | seg={thresholds['seg']:.4f}", flush=True)

    reset_peak_vram()
    t0 = time.time()
    boxes = run_bird_detection_from_paths(
        yolo_path, paths, imgsz=yolo_imgsz, conf=0.01,
        augment=yolo_tta, batch_size=yolo_batch_size, workers=workers,
    )
    log(f"  [Stage 2b] YOLO26x ({len(paths)} birds) done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    t1 = time.time()
    encoded_maps, _, _ = run_segmentation_chunked(
        unetpp_path, segformer_path, paths, save_dir=None,
        scales=seg_scales, batch_size=seg_batch_size, chunk_size=seg_chunk_size, workers=workers,
    )
    seg_label = "UNet++ + SegFormer-B2" if segformer_path else "UNet++ only"
    log(f"  [Stage 2a] {seg_label} done in {time.time() - t1:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    t2 = time.time()
    e_crop, _ = embed_birds_from_paths(
        crop_model_path, paths, mode="crop", boxes=boxes,
        det_min_conf=det_min_conf, batch_size=bird_batch_size, tta=True, workers=workers, return_vis_pngs=False,
    )
    e_seg, _ = embed_birds_from_paths(
        seg_model_path, paths, mode="seg", encoded_maps=encoded_maps,
        batch_size=bird_batch_size, tta=True, workers=workers, return_vis_pngs=False,
    )
    log(f"  [Stage 3a] ResNet-12 crop & seg (separate, not ensembled) done in {time.time() - t2:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    eff_G = min(int(gallery_size), len(classes) - 1)

    # Build 4 small visual demos (1 anchor + eff_G gallery images) without keeping all crops in RAM
    rng = np.random.RandomState(7)
    demo_cls = list(rng.choice(classes, min(len(classes), eff_G + 1), replace=False))
    by_c = {c: np.where(labels == c)[0] for c in demo_cls}
    a_cls = demo_cls[0]
    a_idx = int(rng.choice(by_c[a_cls], 2, replace=False)[0])
    pos_idx = int([i for i in by_c[a_cls] if i != a_idx][0])
    g_match_idx = [pos_idx] + [int(by_c[c][0]) for c in demo_cls[1:eff_G]]
    g_nomatch_idx = [int(by_c[c][0]) for c in demo_cls[1:1 + eff_G]]

    needed_idx = sorted(set([a_idx] + g_match_idx + g_nomatch_idx))
    crop_vis_map, seg_vis_map = {}, {}
    for idx in needed_idx:
        im = load_rgb(paths[idx])
        det = boxes[idx]
        box = det[:4] if (det is not None and det[4] >= det_min_conf) else None
        crop_vis_map[idx] = encode_pil_png(bird_fewshot_input(im, "crop", box=box, margin=0.10))
        cm = decode_mask_png(encoded_maps[idx])
        seg_vis_map[idx] = encode_pil_png(bird_fewshot_input(im, "seg", mask=foreground_from_classmap(cm, "bird"), margin=SEG_CROP_MARGIN, seg_crop=True))

    del encoded_maps
    gc.collect()

    for m_label, emb, vis_map, thr in (("det", e_crop, crop_vis_map, thresholds["crop"]), ("seg", e_seg, seg_vis_map, thresholds["seg"])):
        _save_unseen_result(
            m_label, paths[a_idx], vis_map[a_idx], emb[a_idx],
            [(paths[j], str(labels[j])) for j in g_match_idx],
            [vis_map[j] for j in g_match_idx], emb[g_match_idx],
            thr, out_dir, name_override=f"demo_match_{m_label}", quiet=True,
        )
        _save_unseen_result(
            m_label, paths[a_idx], vis_map[a_idx], emb[a_idx],
            [(paths[j], str(labels[j])) for j in g_nomatch_idx],
            [vis_map[j] for j in g_nomatch_idx], emb[g_nomatch_idx],
            thr, out_dir, name_override=f"demo_no_match_{m_label}", quiet=True,
        )

    elapsed = time.time() - t0
    summary, report_text = _compute_unseen_benchmark(
        e_crop, e_seg, labels, thresholds, thr_src,
        crop_model_path.name, seg_model_path.name,
        source_label=birds_root, out_dir=out_dir,
        species_tag="all" if include_known else "unseen",
        skipped_known=skipped_known, gallery_size=gallery_size, n_trials=n_trials,
        elapsed_s=elapsed, include_known=include_known, has_demos=True,
    )
    log("\n" + report_text + "\n", flush=True)
    return summary


def discover_individual_sets(individual_dir):
    """Find subdirectories containing anchor image(s) alongside candidate images.

    Returns list of (set_name, anchors_list, gallery_paths_list).
    """
    root = Path(individual_dir)
    if not root.is_dir():
        return []
    candidate_dirs = [root]
    for d in root.rglob("*"):
        if not d.is_dir():
            continue
        rel_parts = d.relative_to(root).parts
        if any(p.startswith(".") or p.lower() in SKIP_SUBDIRS for p in rel_parts):
            continue
        candidate_dirs.append(d)

    found = []
    for d in candidate_dirs:
        imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS]
        if not imgs:
            continue
        exact_anchors = [f for f in imgs if f.stem.lower() == "anchor"]
        prefix_anchors = [f for f in imgs if f.stem.lower().startswith("anchor")]
        anchors = sorted(exact_anchors if exact_anchors else prefix_anchors, key=lambda p: natural_sort_key(p.name))
        anchor_set = set(anchors)
        gallery = sorted([f for f in imgs if f not in anchor_set], key=lambda p: natural_sort_key(p.name))
        if anchors and gallery:
            found.append((d, anchors, gallery))

    found.sort(key=lambda item: natural_sort_key(item[0].relative_to(root)))
    raw_names = [d.name for d, _, _ in found]
    name_counts = {}
    for rn in raw_names:
        name_counts[rn] = name_counts.get(rn, 0) + 1

    sets = []
    for d, anchors, gallery in found:
        if d == root:
            set_name = d.name if name_counts.get(d.name, 0) == 1 else "set"
        elif name_counts.get(d.name, 0) == 1:
            set_name = d.name
        else:
            set_name = "_".join(d.relative_to(root).parts)
        sets.append((set_name, anchors, gallery))
    return sets


def part2_individual_sets(
    models_dir, individual_dir, out_dir,
    use_seg_ensemble=True, seg_scales=(512, 640),
    seg_batch_size=2, seg_chunk_size=32,
    yolo_imgsz=768, yolo_tta=True, yolo_batch_size=4, det_min_conf=0.10,
    bird_batch_size=64, threshold_override=None, use_base=False,
    bird_method="seg", workers=4,
):
    """Match each set's anchor image against the candidate images in that same set (no accuracy metrics)."""
    sets = discover_individual_sets(individual_dir)
    out_dir = Path(out_dir) / "unseen_birds"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not sets:
        log(f"Part 2: no individual anchor sets found in {individual_dir}", flush=True)
        return []

    unetpp_path = find_model(models_dir, "segmentation_unetpp_effv2m.pt")
    segformer_path = ensure_segformer(models_dir) if use_seg_ensemble else None
    yolo_path = find_model(models_dir, "bird_detector_yolo.pt")
    if use_base:
        crop_model_path = find_model(models_dir, "bird_resnet12_crop_base.pt", "bird_resnet12_crop_all.pt")
        seg_model_path = find_model(models_dir, "bird_resnet12_seg_base.pt", "bird_resnet12_seg_all.pt")
    else:
        crop_model_path = find_model(models_dir, "bird_resnet12_crop_all.pt", "bird_resnet12_crop_base.pt")
        seg_model_path = find_model(models_dir, "bird_resnet12_seg_all.pt", "bird_resnet12_seg_base.pt")
    for name, p in [
        ("segmentation_unetpp_effv2m.pt", unetpp_path),
        ("bird_detector_yolo.pt", yolo_path),
        ("bird_resnet12_crop_*.pt", crop_model_path),
        ("bird_resnet12_seg_*.pt", seg_model_path),
    ]:
        if p is None:
            raise FileNotFoundError(f"Missing required model '{name}' under {models_dir}")

    thresholds, thr_src = resolve_unseen_thresholds(models_dir, override=threshold_override)

    all_paths = []
    path_to_idx = {}
    for _, set_anchors, set_gallery in sets:
        for p in list(set_anchors) + list(set_gallery):
            sp = str(p)
            if sp not in path_to_idx:
                path_to_idx[sp] = len(all_paths)
                all_paths.append(sp)

    total_anchors = sum(len(a) for _, a, _ in sets)
    log(f"Part 2: {len(sets)} set(s), {total_anchors} anchor(s), {len(all_paths)} unique images in {individual_dir}", flush=True)
    log(f"  Bird embedders: det={crop_model_path.name} | seg={seg_model_path.name}", flush=True)
    log(f"  Thresholds (source: {thr_src}) -> det/crop: {thresholds['crop']:.4f} | seg: {thresholds['seg']:.4f}", flush=True)

    reset_peak_vram()
    t0 = time.time()
    boxes = run_bird_detection_from_paths(
        yolo_path, all_paths, imgsz=yolo_imgsz, conf=0.01,
        augment=yolo_tta, batch_size=yolo_batch_size, workers=workers,
    )
    encoded_maps, _, _ = run_segmentation_chunked(
        unetpp_path, segformer_path, all_paths, save_dir=None,
        scales=seg_scales, batch_size=seg_batch_size, chunk_size=seg_chunk_size, workers=workers,
    )
    e_crop, _, crop_pngs = embed_birds_from_paths(
        crop_model_path, all_paths, mode="crop", boxes=boxes,
        det_min_conf=det_min_conf, batch_size=bird_batch_size, tta=True, workers=workers, return_vis_pngs=True,
    )
    e_seg, _, seg_pngs = embed_birds_from_paths(
        seg_model_path, all_paths, mode="seg", encoded_maps=encoded_maps,
        batch_size=bird_batch_size, tta=True, workers=workers, return_vis_pngs=True,
    )
    del encoded_maps
    gc.collect()
    embed_elapsed = time.time() - t0
    log(f"  Embedded {len(all_paths)} images (det & seg separately) in {embed_elapsed:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    set_records = []
    summary_lines = [f"Individual bird matching ({len(sets)} set(s), primary={bird_method}):"]

    for set_name, set_anchors, set_gallery in sets:
        set_out = out_dir / set_name
        set_out.mkdir(parents=True, exist_ok=True)
        items = [(g, g.name) for g in set_gallery]
        g_idxs = [path_to_idx[str(g)] for g in set_gallery]
        e_g_crop = e_crop[g_idxs]
        e_g_seg = e_seg[g_idxs]
        vis_g_crop = [crop_pngs[j] for j in g_idxs]
        vis_g_seg = [seg_pngs[j] for j in g_idxs]

        pred_txt_blocks = []
        for anchor_path in set_anchors:
            a_idx = path_to_idx[str(anchor_path)]
            d_det, b_det, s_det, _, rank_det = _save_unseen_result(
                "det", anchor_path, crop_pngs[a_idx], e_crop[a_idx], items, vis_g_crop, e_g_crop,
                thresholds["crop"], set_out, quiet=True, section_label="similarity per image", return_ranking=True,
            )
            d_seg, b_seg, s_seg, _, rank_seg = _save_unseen_result(
                "seg", anchor_path, seg_pngs[a_idx], e_seg[a_idx], items, vis_g_seg, e_g_seg,
                thresholds["seg"], set_out, quiet=True, section_label="similarity per image", return_ranking=True,
            )

            primary = d_seg if bird_method == "seg" else d_det
            rank_seg_str = ", ".join(f"{name}={sim:.3f}" for name, sim in rank_seg)
            rank_det_str = ", ".join(f"{name}={sim:.3f}" for name, sim in rank_det)
            seg_disp = (
                f"no match (closest: {b_seg}, sim={s_seg:.4f} < thr={thresholds['seg']:.4f})"
                if d_seg == "no match"
                else f"{d_seg} (sim={s_seg:.4f})"
            )
            det_disp = (
                f"no match (closest: {b_det}, sim={s_det:.4f} < thr={thresholds['crop']:.4f})"
                if d_det == "no match"
                else f"{d_det} (sim={s_det:.4f})"
            )

            block_lines = [
                f"set: {set_name}",
                f"anchor: {anchor_path.name}",
                f"primary_match ({bird_method}): {primary}",
                f"seg: {seg_disp}",
                f"  seg ranking: {rank_seg_str}",
                f"det: {det_disp}",
                f"  det ranking: {rank_det_str}",
            ]
            pred_txt_blocks.append("\n".join(block_lines))

            summary_lines.append(f"  [{set_name}] {anchor_path.name} -> {primary}")
            summary_lines.append(f"    seg: {seg_disp} | {rank_seg_str}")
            summary_lines.append(f"    det: {det_disp} | {rank_det_str}")
            print(f"{set_name}/{anchor_path.name}: {primary}", flush=True)

            set_records.append({
                "set": set_name,
                "anchor": anchor_path.name,
                "matched_image": primary,
                "matched_image_seg": d_seg,
                "best_candidate_seg": b_seg,
                "best_sim_seg": round(s_seg, 4),
                "matched_image_det": d_det,
                "best_candidate_det": b_det,
                "best_sim_det": round(s_det, 4),
                "threshold_seg": round(thresholds["seg"], 4),
                "threshold_det": round(thresholds["crop"], 4),
                "all_sims_seg": rank_seg_str,
                "all_sims_det": rank_det_str,
            })

        (set_out / "prediction.txt").write_text("\n\n".join(pred_txt_blocks) + "\n", encoding="utf-8")

    pd.DataFrame(set_records).to_csv(out_dir / "predictions.csv", index=False)
    summary_lines.append(f"  Outputs saved to: {out_dir}")
    summary_text = "\n".join(summary_lines)
    (out_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    log("\n" + summary_text + "\n", flush=True)
    return set_records


def main():
    repo_root = Path(__file__).resolve().parent
    default_data_dir = str(repo_root / "Vision_data_thrus") if (repo_root / "Vision_data_thrus").is_dir() else None
    ap = argparse.ArgumentParser(
        description="CLI test runner: integrated pipeline (part 1) and individual/unseen-bird matching (part 2)"
    )
    ap.add_argument("--part", choices=["1", "2", "both"], default="both", help="Run part 1 (pipeline), part 2 (unseen/individual birds), or both")
    ap.add_argument("--models-dir", default=str(repo_root / "models"), help="Directory containing model checkpoints")
    ap.add_argument("--data-dir", default=default_data_dir, help="Root test folder containing IntegratedTest/ and IndividualTest/")
    ap.add_argument("--test-dir", default=None, help="Part 1 input folder")
    ap.add_argument("--individual-dir", default=None, help="Part 2 individual sets folder (set*/anchor.* + candidate images)")
    ap.add_argument("--anchor-dir", default=None, help="Part 2 anchor bird folder")
    ap.add_argument("--gallery-dir", default=None, help="Part 2 gallery bird folder")
    ap.add_argument("--output-dir", default=None, help="Output directory")
    ap.add_argument("--no-eval", action="store_true", help="Skip ground-truth accuracy evaluation in Part 1")
    ap.add_argument("--verbose", action="store_true", help="Print stage progress, timings, and summary logs")
    ap.add_argument("--eval-unseen-dir", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--include-known", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--gallery-size", type=int, default=5, help=argparse.SUPPRESS)
    ap.add_argument("--n-trials", type=int, default=3000, help=argparse.SUPPRESS)
    ap.add_argument("--fast", action="store_true", help="Faster single-scale 512px seg + 2-view cat/dog TTA")
    ap.add_argument("--no-seg-ensemble", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--bird-method", choices=["seg", "det"], default="seg", help="Standalone bird branch for line 2 of .txt (never ensembled)")
    ap.add_argument("--threshold", type=float, default=None, help="Override Part 2 no-match thresholds (both det and seg)")
    ap.add_argument("--use-base-for-unseen", action="store_true", help="Use _base.pt (127-class) instead of _all.pt (195-class) in Part 2")
    ap.add_argument("--seg-batch", type=int, default=2, help=argparse.SUPPRESS)
    ap.add_argument("--yolo-batch", type=int, default=4, help=argparse.SUPPRESS)
    ap.add_argument("--catdog-batch", type=int, default=4, help=argparse.SUPPRESS)
    ap.add_argument("--chunk-size", type=int, default=32, help=argparse.SUPPRESS)
    ap.add_argument("--workers", type=int, default=4, help=argparse.SUPPRESS)
    args = ap.parse_args()
    global VERBOSE
    VERBOSE = args.verbose

    data_dir = Path(args.data_dir) if args.data_dir else None
    if args.test_dir:
        test_dir = args.test_dir
    elif data_dir is not None and (data_dir / "IntegratedTest").is_dir():
        test_dir = str(data_dir / "IntegratedTest")
    elif data_dir is not None:
        test_dir = str(data_dir)
    else:
        test_dir = str(repo_root / "test" / "images")

    if args.individual_dir:
        individual_dir = args.individual_dir
    elif (
        not args.anchor_dir
        and not args.gallery_dir
        and data_dir is not None
        and (data_dir / "IndividualTest").is_dir()
    ):
        individual_dir = str(data_dir / "IndividualTest")
    else:
        individual_dir = None

    anchor_dir = args.anchor_dir or str(repo_root / "test" / "anchor")
    gallery_dir = args.gallery_dir or str(repo_root / "test" / "gallery")

    if args.output_dir:
        output_dir = args.output_dir
    elif data_dir is not None:
        output_dir = str(repo_root / "outputs" / data_dir.name)
    else:
        output_dir = str(repo_root / "test" / "outputs")

    seed_everything()
    os.makedirs(output_dir, exist_ok=True)

    gpu_info = f"{torch.cuda.get_device_name(0)} (low_vram={LOW_VRAM})" if USE_AMP else "CPU"
    log(f"Device: {DEVICE} | {gpu_info}", flush=True)

    seg_scales = (512,) if args.fast else (512, 640)
    catdog_views = CATDOG_FAST_VIEWS if args.fast else CATDOG_DEFAULT_VIEWS
    use_seg_ens = not args.no_seg_ensemble

    if args.part in ("1", "both"):
        part1_pipeline(
            args.models_dir, test_dir, output_dir,
            use_seg_ensemble=use_seg_ens, seg_scales=seg_scales,
            seg_batch_size=args.seg_batch, seg_chunk_size=args.chunk_size,
            yolo_tta=not args.fast, yolo_batch_size=args.yolo_batch,
            catdog_views=catdog_views, catdog_batch_size=args.catdog_batch,
            bird_method=args.bird_method, workers=args.workers,
            evaluate_gt=not args.no_eval,
        )
    if args.part in ("2", "both"):
        if args.eval_unseen_dir:
            part2_eval_unseen_folder(
                args.models_dir, args.eval_unseen_dir, output_dir,
                include_known=args.include_known, gallery_size=args.gallery_size, n_trials=args.n_trials,
                use_seg_ensemble=use_seg_ens, seg_scales=seg_scales,
                seg_batch_size=args.seg_batch, seg_chunk_size=args.chunk_size,
                yolo_tta=not args.fast, yolo_batch_size=args.yolo_batch,
                threshold_override=args.threshold, use_base=args.use_base_for_unseen,
                workers=args.workers,
            )
        elif individual_dir is not None:
            part2_individual_sets(
                args.models_dir, individual_dir, output_dir,
                use_seg_ensemble=use_seg_ens, seg_scales=seg_scales,
                seg_batch_size=args.seg_batch, seg_chunk_size=args.chunk_size,
                yolo_tta=not args.fast, yolo_batch_size=args.yolo_batch,
                threshold_override=args.threshold, use_base=args.use_base_for_unseen,
                bird_method=args.bird_method, workers=args.workers,
            )
        else:
            part2_unseen_birds(
                args.models_dir, anchor_dir, gallery_dir, output_dir,
                gallery_size=args.gallery_size, n_trials=args.n_trials,
                use_seg_ensemble=use_seg_ens, seg_scales=seg_scales,
                seg_batch_size=args.seg_batch, seg_chunk_size=args.chunk_size,
                yolo_tta=not args.fast, yolo_batch_size=args.yolo_batch,
                threshold_override=args.threshold, use_base=args.use_base_for_unseen,
                workers=args.workers,
            )


if __name__ == "__main__":
    main()
