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
  python run_tests.py                         # runs Part 1 (pipeline) and Part 2 (unseen birds)
  python run_tests.py --part 1                # integrated pipeline only
  python run_tests.py --part 2                # unseen-bird anchor matching only
  python run_tests.py --part 1 --fast         # single-scale 512px seg + 2-view cat/dog TTA
  python run_tests.py --part 1 --seg-batch 4 --yolo-batch 4 --catdog-batch 4 --workers 4
  python run_tests.py --part 2 --threshold 0.38
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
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
SKIP_SUBDIRS = {"masks", "mask", "bboxes", "bbox"}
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
            print(f"  [{label}] CUDA OOM at batch_size={bs} -> clearing cache and retrying with batch_size={next_bs}", flush=True)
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


def list_images(folder):
    p = Path(folder)
    if not p.is_dir():
        return []
    out = []
    for f in sorted(p.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in IMG_EXTS:
            continue
        rel_dirs = f.relative_to(p).parts[:-1]
        if any(d.lower() in SKIP_SUBDIRS for d in rel_dirs):
            continue
        out.append(f)
    return out


def discover_test_items(test_dir):
    """Discover input images (ignoring masks/bboxes subdirs) and optional ground truth.

    Supports:
      - Structured: <test_dir>/{Birds,Cats,Dogs}/images/<ClassName>/<file>
        (auto-pairs sibling masks/ and bboxes/ if present)
      - Group images: <test_dir>/{Birds,Cats,Dogs}/images/<file>
        (auto-pairs sibling masks/ and bboxes/ if present)
      - Class folders: <test_dir>/{Birds,Cats,Dogs}/<ClassName>/<file>
      - Flat/arbitrary folders: <test_dir>/**/<file> (no ground truth)
    """
    root = Path(test_dir)
    items = []
    for f in list_images(root):
        rel = f.relative_to(root)
        parts = rel.parts
        true_species = None
        true_subclass = None
        gt_mask = None
        gt_bbox = None

        if len(parts) >= 4 and parts[0].lower() in GROUP_TO_SPECIES and parts[1].lower() == "images":
            group_dir = root / parts[0]
            true_species = GROUP_TO_SPECIES[parts[0].lower()]
            true_subclass = parts[2]
            rel_after_images = Path(*parts[2:])
            cand_mask = group_dir / "masks" / rel_after_images.with_suffix(".png")
            cand_bbox = group_dir / "bboxes" / rel_after_images.with_suffix(".txt")
            gt_mask = cand_mask if cand_mask.is_file() else None
            gt_bbox = cand_bbox if cand_bbox.is_file() else None
        elif len(parts) == 3 and parts[0].lower() in GROUP_TO_SPECIES and parts[1].lower() == "images":
            group_dir = root / parts[0]
            true_species = GROUP_TO_SPECIES[parts[0].lower()]
            cand_mask = group_dir / "masks" / f"{f.stem}.png"
            cand_bbox = group_dir / "bboxes" / f"{f.stem}.txt"
            gt_mask = cand_mask if cand_mask.is_file() else None
            gt_bbox = cand_bbox if cand_bbox.is_file() else None
        elif (
            len(parts) == 3
            and parts[0].lower() in GROUP_TO_SPECIES
            and parts[1].lower() not in {"images", "image"}
        ):
            true_species = GROUP_TO_SPECIES[parts[0].lower()]
            true_subclass = parts[1]

        items.append({
            "path": f,
            "rel_path": str(rel),
            "true_species": true_species,
            "true_subclass": true_subclass,
            "gt_mask": gt_mask,
            "gt_bbox": gt_bbox,
        })
    return items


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
    print(f"Downloading segmentation_segformer.pt -> {dst} ...", flush=True)
    try:
        urllib.request.urlretrieve(SEGFORMER_RELEASE_URL, dst)
        print(f"Downloaded {dst.stat().st_size / 1e6:.1f} MB", flush=True)
        return dst
    except Exception as e:
        print(f"WARNING: could not download segmentation_segformer.pt ({e}); falling back to UNet++ only.", flush=True)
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
                print(f"  [Stage 1] {done}/{total} | {el:.1f}s | ETA {fmt_eta(el, done, total)}", flush=True)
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
    scales=(512, 640), batch_size=4, chunk_size=32, workers=4,
):
    """Low-RAM streaming UNet++ + SegFormer-B2 multi-scale TTA ensemble returning PNG-encoded masks."""
    use_ens = segformer_path is not None
    unet_model = load_unetpp(unetpp_path)
    sf_model = load_segformer(segformer_path) if use_ens else None
    im_mean = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
    im_std = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)
    w_u, w_s = SEG_ENSEMBLE_WEIGHTS

    total = len(image_paths)
    n_chunks = math.ceil(total / chunk_size)
    encoded_maps = []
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

        for p_img, im, pb in zip(chunk_paths, chunk_imgs, p_blend):
            pb_full = F.interpolate(pb[None], size=(im.height, im.width), mode="bilinear", align_corners=False)
            pred_cm = pb_full[0].argmax(0).byte().cpu().numpy()
            if save_dir is not None:
                Image.fromarray(colorize_mask(pred_cm)).save(Path(save_dir) / f"{Path(p_img).stem}_segmentation.png")
            encoded_maps.append(encode_mask_png(pred_cm))

        del chunk_imgs, p_blend
        gc.collect()
        if n_chunks > 1:
            el = time.time() - t0
            print(f"  [Stage 2a] chunk {c_idx}/{n_chunks} ({end}/{total} imgs) | {el:.1f}s | ETA {fmt_eta(el, end, total)} | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    del unet_model, sf_model
    free_gpu()
    return encoded_maps


# ==========================================================================
# Stage 2b: YOLO26x Bird Detector (notebook 03)
# ==========================================================================
def run_bird_detection_from_paths(yolo_path, bird_paths, imgsz=768, conf=0.01, augment=True, batch_size=4, workers=4):
    from ultralytics import YOLO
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
            print(f"  [Stage 2b] CUDA OOM at batch_size={bs} -> retrying with batch_size={next_bs}", flush=True)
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
            print(f"  [Stage 2b] YOLO26x {idx}/{total} | {el:.1f}s | ETA {fmt_eta(el, idx, total)} | peak VRAM {peak_vram_mb():.0f} MB", flush=True)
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
                print(f"  [Stage 3a-{mode}] {end}/{total} | {el:.1f}s | ETA {fmt_eta(el, end, total)}", flush=True)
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
                    print(f"  [Stage 3b] {Path(ckpt_path).name} {end}/{total} | {el:.1f}s | ETA {fmt_eta(el, end, total)} | peak VRAM {peak_vram_mb():.0f} MB", flush=True)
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


def _load_ckpt_classes(ckpt_path, key):
    if ckpt_path is None:
        return None
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    val = ck.get(key)
    del ck
    return list(val) if val is not None else None


def evaluate_part1_outputs(
    items, records, encoded_maps, dets_by_idx,
    bird_classes, catdog_classes, det_min_conf, out_dir,
):
    """Automatically evaluate Part 1 predictions against any discovered ground truth."""
    n_sp = sum(1 for it in items if it["true_species"] is not None)
    n_sub = sum(1 for it in items if it["true_subclass"] is not None)
    n_mask = sum(1 for it in items if it["gt_mask"] is not None and it["true_species"] is not None)
    n_bbox = sum(1 for it in items if it["gt_bbox"] is not None and it["true_species"] == "bird")
    if n_sp == 0 and n_sub == 0 and n_mask == 0 and n_bbox == 0:
        return None

    bird_known = set(bird_classes) if bird_classes is not None else None
    catdog_known = set(catdog_classes) if catdog_classes is not None else None

    for it, r in zip(items, records):
        t_sp = it["true_species"]
        t_sub = it["true_subclass"]
        if t_sp is not None:
            r["true_species"] = t_sp
            r["species_correct"] = (r["species"] == t_sp)
        if t_sub is not None:
            r["true_subclass"] = t_sub
            if t_sp == "bird" and bird_known is not None:
                is_known = t_sub in bird_known
            elif t_sp in ("cat", "dog") and catdog_known is not None:
                is_known = t_sub in catdog_known
            else:
                is_known = None
            r["subclass_known"] = is_known
            r["subclass_correct"] = (r["species"] == t_sp and r["subclass"] == t_sub) if is_known else None

    summary = {"n_images": len(items), "gt_counts": {"species": n_sp, "subclass": n_sub, "masks": n_mask, "bboxes": n_bbox}}

    # Stage 1: Species classification
    if n_sp > 0:
        sp_to_i = {s: i for i, s in enumerate(SPECIES)}
        cm = [[0, 0, 0] for _ in range(3)]
        correct = 0
        per_species = {}
        for sp in SPECIES:
            sub = [(it["true_species"], r["species"]) for it, r in zip(items, records) if it["true_species"] == sp]
            if sub:
                c = sum(1 for t, p in sub if t == p)
                per_species[sp] = {"correct": c, "total": len(sub), "acc": round(c / len(sub), 6)}
        for it, r in zip(items, records):
            t_sp = it["true_species"]
            if t_sp is None:
                continue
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

    # Stage 2a: 4-class segmentation vs ground-truth binary masks
    if n_mask > 0:
        cm4 = np.zeros((4, 4), dtype=np.int64)
        fg_ious = []
        fg_dices = []
        n_eval = 0
        for i, (it, r) in enumerate(zip(items, records)):
            if it["gt_mask"] is None or it["true_species"] is None:
                continue
            pred_cm = decode_mask_png(encoded_maps[i])
            gt_raw = cv2.imread(str(it["gt_mask"]), cv2.IMREAD_GRAYSCALE)
            if gt_raw is None:
                continue
            if gt_raw.shape != pred_cm.shape:
                gt_raw = cv2.resize(gt_raw, (pred_cm.shape[1], pred_cm.shape[0]), interpolation=cv2.INTER_NEAREST)
            seg_id = SPECIES_TO_SEG_ID[it["true_species"]]
            gt_fg = gt_raw >= 128
            pred_fg = pred_cm == seg_id
            gt_cm = np.zeros_like(pred_cm, dtype=np.uint8)
            gt_cm[gt_fg] = seg_id

            cm4 += np.bincount(gt_cm.ravel().astype(np.int32) * 4 + pred_cm.ravel().astype(np.int32), minlength=16).reshape(4, 4)
            inter = int(np.logical_and(gt_fg, pred_fg).sum())
            union = int(np.logical_or(gt_fg, pred_fg).sum())
            denom = int(gt_fg.sum()) + int(pred_fg.sum())
            iou_i = (inter / union) if union > 0 else 1.0
            dice_i = (2.0 * inter / denom) if denom > 0 else 1.0
            fg_ious.append(iou_i)
            fg_dices.append(dice_i)
            r["seg_iou"] = round(iou_i, 4)
            r["seg_dice"] = round(dice_i, 4)
            n_eval += 1

        if n_eval > 0:
            total_px = int(cm4.sum())
            pixel_acc = float(np.trace(cm4) / total_px) if total_px > 0 else 0.0
            per_cls_iou = {}
            per_cls_dice = {}
            for cid, cname in enumerate(SEG_CLASSES):
                gt_sup = int(cm4[cid, :].sum())
                if gt_sup == 0:
                    continue
                tp = int(cm4[cid, cid])
                fp = int(cm4[:, cid].sum()) - tp
                fn = gt_sup - tp
                per_cls_iou[cname] = round(tp / (tp + fp + fn), 6) if (tp + fp + fn) > 0 else 0.0
                per_cls_dice[cname] = round((2.0 * tp) / (2 * tp + fp + fn), 6) if (2 * tp + fp + fn) > 0 else 0.0
            summary["stage2a_segmentation"] = {
                "n_evaluated": n_eval,
                "pixel_acc": round(pixel_acc, 6),
                "mIoU": round(float(np.mean(list(per_cls_iou.values()))), 6) if per_cls_iou else 0.0,
                "mDice": round(float(np.mean(list(per_cls_dice.values()))), 6) if per_cls_dice else 0.0,
                "mean_fg_iou": round(float(np.mean(fg_ious)), 6),
                "mean_fg_dice": round(float(np.mean(fg_dices)), 6),
                "IoU": per_cls_iou,
                "Dice": per_cls_dice,
            }

    # Stage 2b: Bird detection IoU vs ground-truth bboxes
    if n_bbox > 0:
        routed_ious = []
        no_det = 0
        total_bb = 0
        for i, (it, r) in enumerate(zip(items, records)):
            if it["gt_bbox"] is None or it["true_species"] != "bird":
                continue
            vals = it["gt_bbox"].read_text(encoding="utf-8").strip().split()
            if len(vals) < 4:
                continue
            gt_box = [float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])]
            total_bb += 1
            if r["species"] == "bird":
                det = dets_by_idx.get(i)
                if det is not None and det[4] >= det_min_conf:
                    iou = box_iou(gt_box, det[:4])
                else:
                    iou = 0.0
                    no_det += 1
                routed_ious.append(iou)
                r["det_iou"] = round(iou, 4)
        if total_bb > 0:
            summary["stage2b_bird_detection"] = {
                "routed_true_birds": len(routed_ious),
                "total_true_birds_with_bbox": total_bb,
                "mean_IoU_routed": round(float(np.mean(routed_ious)), 6) if routed_ious else 0.0,
                "acc_IoU>=0.50_routed": round(float(np.mean([v >= 0.50 for v in routed_ious])), 6) if routed_ious else 0.0,
                "acc_IoU>=0.75_routed": round(float(np.mean([v >= 0.75 for v in routed_ious])), 6) if routed_ious else 0.0,
                f"no_detection_at_conf{det_min_conf}": no_det,
            }

    # Stage 3a (Birds) & 3b (Cats/Dogs): known vs unseen separation
    if n_sub > 0:
        bird_items = [(it, r) for it, r in zip(items, records) if it["true_species"] == "bird" and it["true_subclass"] is not None]
        if bird_items and bird_known is not None:
            b_known = [(it, r) for it, r in bird_items if it["true_subclass"] in bird_known]
            b_unseen = [(it, r) for it, r in bird_items if it["true_subclass"] not in bird_known]
            b_routed = [(it, r) for it, r in b_known if r["species"] == "bird"]
            summary["stage3a_bird_recognition"] = {
                "n_true_birds_known": len(b_known),
                "n_routed_birds_known": len(b_routed),
                "n_unseen_birds": len(b_unseen),
                "unseen_bird_classes": sorted({it["true_subclass"] for it, _ in b_unseen}),
                "det_top1_acc_all": round(sum(1 for it, r in b_known if r["species"] == "bird" and r.get("subclass_detection") == it["true_subclass"]) / len(b_known), 6) if b_known else None,
                "seg_top1_acc_all": round(sum(1 for it, r in b_known if r["species"] == "bird" and r.get("subclass_segmentation") == it["true_subclass"]) / len(b_known), 6) if b_known else None,
                "det_top1_acc_routed": round(sum(1 for it, r in b_routed if r.get("subclass_detection") == it["true_subclass"]) / len(b_routed), 6) if b_routed else None,
                "seg_top1_acc_routed": round(sum(1 for it, r in b_routed if r.get("subclass_segmentation") == it["true_subclass"]) / len(b_routed), 6) if b_routed else None,
            }

        pet_items = [(it, r) for it, r in zip(items, records) if it["true_species"] in ("cat", "dog") and it["true_subclass"] is not None]
        if pet_items and catdog_known is not None:
            p_known = [(it, r) for it, r in pet_items if it["true_subclass"] in catdog_known]
            p_unseen = [(it, r) for it, r in pet_items if it["true_subclass"] not in catdog_known]
            p_routed = [(it, r) for it, r in p_known if r["species"] == it["true_species"]]
            c_known = [(it, r) for it, r in p_known if it["true_species"] == "cat"]
            c_routed = [(it, r) for it, r in c_known if r["species"] == "cat"]
            d_known = [(it, r) for it, r in p_known if it["true_species"] == "dog"]
            d_routed = [(it, r) for it, r in d_known if r["species"] == "dog"]
            summary["stage3b_catdog_recognition"] = {
                "n_true_pets_known": len(p_known),
                "n_routed_pets_known": len(p_routed),
                "n_unseen_pets": len(p_unseen),
                "unseen_pet_classes": sorted({it["true_subclass"] for it, _ in p_unseen}),
                "catdog_seg_acc_all": round(sum(1 for it, r in p_known if r["species"] == it["true_species"] and r.get("subclass") == it["true_subclass"]) / len(p_known), 6) if p_known else None,
                "catdog_seg_acc_routed": round(sum(1 for it, r in p_routed if r.get("subclass") == it["true_subclass"]) / len(p_routed), 6) if p_routed else None,
                "cat_seg_acc_all": round(sum(1 for it, r in c_known if r["species"] == "cat" and r.get("subclass") == it["true_subclass"]) / len(c_known), 6) if c_known else None,
                "cat_seg_acc_routed": round(sum(1 for it, r in c_routed if r.get("subclass") == it["true_subclass"]) / len(c_routed), 6) if c_routed else None,
                "dog_seg_acc_all": round(sum(1 for it, r in d_known if r["species"] == "dog" and r.get("subclass") == it["true_subclass"]) / len(d_known), 6) if d_known else None,
                "dog_seg_acc_routed": round(sum(1 for it, r in d_routed if r.get("subclass") == it["true_subclass"]) / len(d_routed), 6) if d_routed else None,
            }

        # End-to-End exact accuracy on known-subclass images
        known_all = [(it, r) for it, r in zip(items, records) if r.get("subclass_known") is True]
        if known_all:
            e2e = {
                "overall_correct": sum(1 for it, r in known_all if r["species"] == it["true_species"] and r.get("subclass") == it["true_subclass"]),
                "overall_total": len(known_all),
            }
            e2e["overall_exact_acc"] = round(e2e["overall_correct"] / e2e["overall_total"], 6)
            for sp in SPECIES:
                sub = [(it, r) for it, r in known_all if it["true_species"] == sp]
                if sub:
                    c = sum(1 for it, r in sub if r["species"] == sp and r.get("subclass") == it["true_subclass"])
                    e2e[f"{sp}_e2e_acc"] = round(c / len(sub), 6)
                    e2e[f"{sp}_e2e_correct"] = c
                    e2e[f"{sp}_e2e_total"] = len(sub)
            summary["end_to_end"] = e2e

    out_json = Path(out_dir) / "evaluation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n  === Automatic Ground-Truth Evaluation ===", flush=True)
    if "stage1" in summary:
        s1 = summary["stage1"]
        parts = ", ".join(f"{k}: {v['correct']}/{v['total']} ({100*v['acc']:.2f}%)" for k, v in s1["per_species"].items())
        print(f"  [Eval Stage 1]  Species acc: {s1['correct']}/{s1['total']} ({100*s1['acc']:.2f}%) | {parts}", flush=True)
    if "stage2a_segmentation" in summary:
        s2 = summary["stage2a_segmentation"]
        print(
            f"  [Eval Stage 2a] Seg (n={s2['n_evaluated']}): pixel_acc={100*s2['pixel_acc']:.2f}% | "
            f"mIoU={s2['mIoU']:.4f} | mDice={s2['mDice']:.4f} | "
            f"mean_fg_IoU={s2['mean_fg_iou']:.4f} | mean_fg_Dice={s2['mean_fg_dice']:.4f}",
            flush=True,
        )
    if "stage2b_bird_detection" in summary:
        sd = summary["stage2b_bird_detection"]
        print(
            f"  [Eval Stage 2b] Bird det (routed {sd['routed_true_birds']}/{sd['total_true_birds_with_bbox']}): "
            f"mean_IoU={sd['mean_IoU_routed']:.4f} | IoU>=0.5={100*sd['acc_IoU>=0.50_routed']:.2f}% | "
            f"IoU>=0.75={100*sd['acc_IoU>=0.75_routed']:.2f}%",
            flush=True,
        )
    if "stage3a_bird_recognition" in summary:
        sb = summary["stage3a_bird_recognition"]
        det_a = f"{100*sb['det_top1_acc_all']:.2f}%" if sb["det_top1_acc_all"] is not None else "n/a"
        seg_a = f"{100*sb['seg_top1_acc_all']:.2f}%" if sb["seg_top1_acc_all"] is not None else "n/a"
        print(
            f"  [Eval Stage 3a] Birds (known={sb['n_true_birds_known']}, unseen={sb['n_unseen_birds']}): "
            f"det_top1={det_a} | seg_top1={seg_a}",
            flush=True,
        )
    if "stage3b_catdog_recognition" in summary:
        sp = summary["stage3b_catdog_recognition"]
        all_a = f"{100*sp['catdog_seg_acc_all']:.2f}%" if sp["catdog_seg_acc_all"] is not None else "n/a"
        cat_a = f"{100*sp['cat_seg_acc_all']:.2f}%" if sp["cat_seg_acc_all"] is not None else "n/a"
        dog_a = f"{100*sp['dog_seg_acc_all']:.2f}%" if sp["dog_seg_acc_all"] is not None else "n/a"
        print(
            f"  [Eval Stage 3b] Cats & Dogs (known={sp['n_true_pets_known']}, unseen={sp['n_unseen_pets']}): "
            f"overall={all_a} | cat={cat_a} | dog={dog_a}",
            flush=True,
        )
    if "end_to_end" in summary:
        e2 = summary["end_to_end"]
        print(f"  [Eval E2E]      Known classes exact acc: {e2['overall_correct']}/{e2['overall_total']} ({100*e2['overall_exact_acc']:.2f}%)", flush=True)
    print(f"  Evaluation summary -> {out_json}\n", flush=True)
    return summary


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
    bird_method="seg", workers=4,
):
    out_dir = Path(out_dir) / "pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = discover_test_items(test_dir)
    image_paths = [str(it["path"]) for it in items]
    print(f"PART 1 (Integrated Pipeline): {len(image_paths)} image(s) in {test_dir}", flush=True)
    gt_sp = sum(1 for it in items if it["true_species"] is not None)
    gt_sub = sum(1 for it in items if it["true_subclass"] is not None)
    gt_mask = sum(1 for it in items if it["gt_mask"] is not None)
    gt_bbox = sum(1 for it in items if it["gt_bbox"] is not None)
    if gt_sp or gt_sub or gt_mask or gt_bbox:
        print(
            f"  Detected ground truth: species={gt_sp}, subclasses={gt_sub}, "
            f"masks={gt_mask}, bboxes={gt_bbox} (masks/ & bboxes/ excluded from inference)",
            flush=True,
        )
    print(f"  Settings: seg_batch={seg_batch_size}, chunk={seg_chunk_size}, yolo_batch={yolo_batch_size}, catdog_batch={catdog_batch_size}, workers={workers}, bird_method={bird_method}", flush=True)
    if not image_paths:
        print(f"  No images found. Place test images in: {test_dir}", flush=True)
        return []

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

    reset_peak_vram()
    t_total = time.time()

    # Stage 1: bird / cat / dog
    t0 = time.time()
    species_list, sp_confs = run_stage1_from_paths(stage1_path, image_paths, batch_size=64, workers=workers)
    print(f"  [Stage 1] ConvNeXt-Tiny done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    # Stage 2a: 4-class segmentation (streams chunks + saves masks immediately + lossless PNG bytes)
    t0 = time.time()
    encoded_maps = run_segmentation_chunked(
        unetpp_path, segformer_path, image_paths, save_dir=out_dir,
        scales=seg_scales, batch_size=seg_batch_size, chunk_size=seg_chunk_size, workers=workers,
    )
    seg_label = "UNet++ + SegFormer-B2" if segformer_path else "UNet++ only"
    print(f"  [Stage 2a] {seg_label} done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    bird_idx = [i for i, s in enumerate(species_list) if s == "bird"]
    pet_idx = [i for i, s in enumerate(species_list) if s != "bird"]
    records = [
        {"image": Path(it["path"]).name, "path": it["rel_path"], "species": s, "species_conf": round(c, 4)}
        for it, s, c in zip(items, species_list, sp_confs)
    ]
    dets_by_idx = {}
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
        print(f"  [Stage 2b] YOLO26x ({len(bird_idx)} birds) done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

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
        print(f"  [Stage 3a] ResNet-12 crop & seg (separate, not ensembled; {len(bird_idx)} birds) done in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

        for k, idx in enumerate(bird_idx):
            p = Path(image_paths[idx])
            det = dets[k]
            sub_det = bird_classes[int(s_det[k].argmax())]
            sub_seg = bird_classes[int(s_seg[k].argmax())]
            sub_primary = sub_seg if bird_method == "seg" else sub_det
            records[idx].update(
                subclass=sub_primary,
                subclass_detection=sub_det,
                subclass_segmentation=sub_seg,
                det_conf=round(det[4], 4) if det is not None else 0.0,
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
        print(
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

    # Ensure known class lists are available for GT evaluation even if one branch had 0 routed images
    if bird_classes is None and any(it["true_species"] == "bird" and it["true_subclass"] is not None for it in items):
        bird_classes = _load_ckpt_classes(bird_crop_path, "proto_classes")
    if catdog_classes is None and any(it["true_species"] in ("cat", "dog") and it["true_subclass"] is not None for it in items):
        catdog_classes = _load_ckpt_classes(catdog_seg_paths[0] if catdog_seg_paths else None, "classes")

    evaluate_part1_outputs(
        items, records, encoded_maps, dets_by_idx,
        bird_classes, catdog_classes, det_min_conf, out_dir,
    )

    del encoded_maps
    gc.collect()

    elapsed = time.time() - t_total
    pd.DataFrame(records).to_csv(out_dir / "predictions.csv", index=False)
    for i, r in enumerate(records[:50], 1):
        extra = (
            f"  [det: {r['subclass_detection']} | seg: {r['subclass_segmentation']}]"
            if r["species"] == "bird" else ""
        )
        print(f"  [{i}/{len(records)}] {r['image']}: {r['species']} -> {r['subclass']}{extra}", flush=True)
    if len(records) > 50:
        print(f"  ... ({len(records) - 50} more rows written to {out_dir / 'predictions.csv'})", flush=True)
    print(f"  Total: {elapsed:.1f}s ({1000 * elapsed / len(records):.0f} ms/img) | peak VRAM {peak_vram_mb():.0f} MB | outputs -> {out_dir}", flush=True)

    # Save summary grid (up to 12 images)
    n = min(len(records), 12)
    src = {r["path"]: str(it["path"]) for it, r in zip(items, records)}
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
    plt.tight_layout()
    plt.savefig(out_dir / "summary.png", dpi=90)
    plt.close()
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


def _save_unseen_result(method_label, anchor, vis_a_png, e_a, items, vis_g_pngs, e_g, threshold, out_dir):
    sims = (e_g @ e_a).numpy()
    table = pd.DataFrame({
        "image": [p.name for p, _ in items],
        "category": [c for _, c in items],
        "similarity": sims.round(4),
    })
    per_cat = table.groupby("category").similarity.mean().sort_values(ascending=False)
    best_cat, best_sim = per_cat.index[0], float(per_cat.iloc[0])
    decision = best_cat if best_sim >= threshold else "no match"
    lines = [
        f"method: {method_label}",
        f"anchor: {anchor.name}",
        f"result: {decision}",
        f"best similarity: {best_sim:.4f} ('{best_cat}') | threshold {threshold:.4f}",
        "",
        "similarity per category:",
    ] + [f"  {c}: {s:.4f}" for c, s in per_cat.items()]
    (out_dir / f"{anchor.stem}_{method_label}_result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    order = np.argsort(-sims)
    n = len(order) + 1
    ncols = min(n, 6)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.4 * nrows), squeeze=False)
    for a in axes.ravel():
        a.axis("off")
    axes[0, 0].imshow(decode_pil_png(vis_a_png))
    axes[0, 0].set_title(f"ANCHOR [{method_label}]\n-> {decision}", fontsize=9, fontweight="bold")
    for k, j in enumerate(order, start=1):
        a = axes.ravel()[k]
        a.imshow(decode_pil_png(vis_g_pngs[j]))
        color = "green" if (decision != "no match" and items[j][1] == best_cat) else "black"
        a.set_title(f"{items[j][1][:22]}\ncos {sims[j]:.3f}", fontsize=8, color=color)
    plt.tight_layout()
    plt.savefig(out_dir / f"{anchor.stem}_{method_label}_result.png", dpi=90)
    plt.close()


def part2_unseen_birds(
    models_dir, anchor_dir, gallery_dir, out_dir,
    use_seg_ensemble=True, seg_scales=(512, 640),
    seg_batch_size=2, seg_chunk_size=32,
    yolo_imgsz=768, yolo_tta=True, yolo_batch_size=4, det_min_conf=0.10,
    bird_batch_size=64, threshold_override=None, use_base=False, workers=4,
):
    out_dir = Path(out_dir) / "unseen_birds"
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors = list_images(anchor_dir)
    gdir = Path(gallery_dir)
    subdirs = sorted(d for d in gdir.iterdir() if d.is_dir()) if gdir.is_dir() else []
    items = (
        [(p, d.name) for d in subdirs for p in list_images(d)]
        if subdirs
        else [(p, p.stem) for p in list_images(gdir)]
    )
    print(f"PART 2 (Unseen Bird Matching — separate det & seg, NO ensembling): {len(anchors)} anchor(s), {len(items)} gallery image(s)", flush=True)
    if not anchors or not items:
        print(f"  Place anchor image(s) in {anchor_dir} and gallery images in {gallery_dir}", flush=True)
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
    print(f"  Bird embedders: det={crop_model_path.name} | seg={seg_model_path.name}", flush=True)

    thresholds, thr_src = resolve_unseen_thresholds(models_dir, override=threshold_override)
    print(f"  Thresholds (source: {thr_src}) -> det/crop: {thresholds['crop']:.4f} | seg: {thresholds['seg']:.4f}", flush=True)

    reset_peak_vram()
    t0 = time.time()
    all_paths = [str(p) for p, _ in items] + [str(a) for a in anchors]
    boxes = run_bird_detection_from_paths(
        yolo_path, all_paths, imgsz=yolo_imgsz, conf=0.01,
        augment=yolo_tta, batch_size=yolo_batch_size, workers=workers,
    )
    encoded_maps = run_segmentation_chunked(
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
    print(f"  Embedded {len(all_paths)} images (det & seg separately) in {time.time() - t0:.1f}s | peak VRAM {peak_vram_mb():.0f} MB", flush=True)

    ng = len(items)
    for k, anchor in enumerate(anchors):
        _save_unseen_result("det", anchor, crop_pngs[ng + k], e_crop[ng + k], items, crop_pngs[:ng], e_crop[:ng], thresholds["crop"], out_dir)
        _save_unseen_result("seg", anchor, seg_pngs[ng + k], e_seg[ng + k], items, seg_pngs[:ng], e_seg[:ng], thresholds["seg"], out_dir)
    print(f"  outputs -> {out_dir}", flush=True)


def main():
    repo_root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="CLI test runner: integrated pipeline (part 1) and unseen-bird matching (part 2)"
    )
    ap.add_argument("--part", choices=["1", "2", "both"], default="both")
    ap.add_argument("--models-dir", default=str(repo_root / "models"))
    ap.add_argument("--test-dir", default=str(repo_root / "test" / "images"))
    ap.add_argument("--anchor-dir", default=str(repo_root / "test" / "anchor"))
    ap.add_argument("--gallery-dir", default=str(repo_root / "test" / "gallery"))
    ap.add_argument("--output-dir", default=str(repo_root / "test" / "outputs"))
    ap.add_argument("--fast", action="store_true", help="Single-scale 512px seg + 2-view cat/dog TTA")
    ap.add_argument("--no-seg-ensemble", action="store_true", help="Use UNet++ only (skip SegFormer-B2)")
    ap.add_argument("--bird-method", choices=["seg", "det"], default="seg", help="Standalone bird branch for line 2 of .txt (never ensembled)")
    ap.add_argument("--threshold", type=float, default=None, help="Override Part 2 no-match thresholds (both det and seg)")
    ap.add_argument("--use-base-for-unseen", action="store_true", help="Use _base.pt (127-class) instead of _all.pt (195-class) in Part 2")
    ap.add_argument("--seg-batch", type=int, default=2, help="Segmentation GPU batch size (2 is sweet spot for 4 GB WDDM; 4 spills to shared RAM)")
    ap.add_argument("--yolo-batch", type=int, default=4, help="YOLO26x GPU batch size (auto-halves on OOM)")
    ap.add_argument("--catdog-batch", type=int, default=4, help="Cat/Dog EVA-02 GPU batch size (auto-halves on OOM)")
    ap.add_argument("--chunk-size", type=int, default=32, help="Images processed per segmentation chunk (bounds RAM)")
    ap.add_argument("--workers", type=int, default=4, help="CPU threads for parallel image loading")
    args = ap.parse_args()

    seed_everything()
    for d in (args.test_dir, args.anchor_dir, args.gallery_dir, args.output_dir):
        os.makedirs(d, exist_ok=True)

    gpu_info = f"{torch.cuda.get_device_name(0)} (low_vram={LOW_VRAM})" if USE_AMP else "CPU"
    print(f"Device: {DEVICE} | {gpu_info}", flush=True)

    seg_scales = (512,) if args.fast else (512, 640)
    catdog_views = CATDOG_FAST_VIEWS if args.fast else CATDOG_DEFAULT_VIEWS
    use_seg_ens = not args.no_seg_ensemble

    if args.part in ("1", "both"):
        part1_pipeline(
            args.models_dir, args.test_dir, args.output_dir,
            use_seg_ensemble=use_seg_ens, seg_scales=seg_scales,
            seg_batch_size=args.seg_batch, seg_chunk_size=args.chunk_size,
            yolo_tta=not args.fast, yolo_batch_size=args.yolo_batch,
            catdog_views=catdog_views, catdog_batch_size=args.catdog_batch,
            bird_method=args.bird_method, workers=args.workers,
        )
    if args.part in ("2", "both"):
        part2_unseen_birds(
            args.models_dir, args.anchor_dir, args.gallery_dir, args.output_dir,
            use_seg_ensemble=use_seg_ens, seg_scales=seg_scales,
            seg_batch_size=args.seg_batch, seg_chunk_size=args.chunk_size,
            yolo_tta=not args.fast, yolo_batch_size=args.yolo_batch,
            threshold_override=args.threshold, use_base=args.use_base_for_unseen,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
