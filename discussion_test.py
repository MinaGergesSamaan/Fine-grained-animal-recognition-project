"""Discussion test script: same code as 08_discussion_test.ipynb.
Usage (in the project folder):  python discussion_test.py [--part 1|2|both]
"""
# ==========================================================================
# PATHS: the only things you need to change (already set for your PC)
# ==========================================================================
import os
PROJECT_DIR  = os.environ.get("VISION_PROJECT_DIR", r"C:\University\Fourth year\Vision project")
if not os.path.isdir(PROJECT_DIR):          # e.g. a teammate's PC: use the repository folder
    PROJECT_DIR = os.getcwd()
    if os.path.basename(PROJECT_DIR) == "notebooks":
        PROJECT_DIR = os.path.dirname(PROJECT_DIR)
MODELS_DIR   = os.path.join(PROJECT_DIR, "models")                      # put the downloaded .pt / .json files here
TEST_DIR     = os.path.join(PROJECT_DIR, "discussion", "test_images")   # Part 1: the TA's images (cat / dog / bird)
ANCHOR_DIR   = os.path.join(PROJECT_DIR, "discussion", "anchor")        # Part 2: ONE anchor (reference) bird image
GALLERY_DIR  = os.path.join(PROJECT_DIR, "discussion", "gallery")       # Part 2: the N unseen-bird images (flat or 1 sub-folder per category)
OUTPUT_DIR   = os.path.join(PROJECT_DIR, "discussion", "outputs")       # results are written here
# ==========================================================================

import sys, glob, json, time, math, subprocess, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                     # plain script: save figures, do not open windows
import matplotlib.pyplot as plt
from PIL import Image, ImageFile, ImageDraw
ImageFile.LOAD_TRUNCATED_IMAGES = True
SHOW = "ipykernel" in sys.modules

def ensure_package(import_name, pip_name=None):
    try:
        __import__(import_name)
    except ImportError:
        print(f"Installing {pip_name or import_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or import_name])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEG_CLASSES = ["background", "bird", "cat", "dog"]
SEG_COLORS = np.array([[0, 0, 0], [230, 60, 60], [60, 200, 80], [60, 120, 240]], dtype=np.uint8)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def load_rgb(path): return Image.open(path).convert("RGB")
def apply_mask(img, mask):
    arr = np.array(img).copy(); arr[~mask] = 0; return Image.fromarray(arr)
def crop_with_margin(img, box, margin=0.1):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
    x1, y1 = max(0, x1 - margin * w), max(0, y1 - margin * h)
    x2, y2 = min(img.width, x2 + margin * w), min(img.height, y2 + margin * h)
    if x2 - x1 < 2 or y2 - y1 < 2: return img
    return img.crop((int(x1), int(y1), int(math.ceil(x2)), int(math.ceil(y2))))
def pad_to_square(img, fill=0):
    w, h = img.size; s = max(w, h)
    out = Image.new("RGB", (s, s), (fill, fill, fill)); out.paste(img, ((s - w) // 2, (s - h) // 2)); return out
def colorize_mask(class_map): return SEG_COLORS[np.clip(class_map, 0, len(SEG_COLORS) - 1)]
SEG_CROP_MARGIN = 0.10
def mask_bbox(mask):
    ys, xs = np.where(mask)
    return None if len(xs) == 0 else [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
def segmented_crop(img, mask, margin=SEG_CROP_MARGIN):
    out = apply_mask(img, mask); b = mask_bbox(mask)
    return crop_with_margin(out, b, margin) if b is not None else out
def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS) if Path(folder).is_dir() else []

def find_model(*names):
    """Looks in MODELS_DIR first, then anywhere inside the project folder (e.g. extracted Kaggle output zips)."""
    for name in names:
        if (Path(MODELS_DIR) / name).exists():
            return Path(MODELS_DIR) / name
    for name in names:
        hits = [h for h in glob.glob(os.path.join(PROJECT_DIR, "**", name), recursive=True) if "Dataset" not in Path(h).parts]
        if hits:
            return Path(sorted(hits)[0])
    return None

for d in (MODELS_DIR, TEST_DIR, ANCHOR_DIR, GALLERY_DIR, OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)
print("device:", DEVICE, f"({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else "(CPU: ~1-3 s per image)")

# ==========================================================================
# Loaders / inference helpers for models trained in the other notebooks
# ==========================================================================
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
ensure_package("timm")
import timm

def norm_tf(img_size):
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

# ---------- stage-1 classifier ----------
def load_stage1(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = timm.create_model(ck["arch"], pretrained=False, num_classes=len(ck["classes"]))
    m.load_state_dict(ck["state_dict"]); m.eval().to(DEVICE)
    tf = T.Compose([T.Resize(int(ck["img_size"] * 1.14)), T.CenterCrop(ck["img_size"]), T.ToTensor(),
                    T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return m, tf, ck["classes"]

@torch.no_grad()
def predict_stage1(model, tf, classes, img):
    x = tf(img).unsqueeze(0).to(DEVICE)
    with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
        p = (model(x).float().softmax(1) + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
    p = p[0].cpu().numpy()
    return classes[int(p.argmax())], float(p.max())

# ---------- SegFormer segmentation ----------
def load_segformer(path):
    ensure_package("transformers")
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = SegformerForSemanticSegmentation(SegformerConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"]); m.eval().to(DEVICE)
    return m, ck["img_size"]

@torch.no_grad()
def predict_seg_masks(seg_model, seg_size, imgs, batch_size=16):
    """Returns a list of (H, W) uint8 class maps (0 bg, 1 bird, 2 cat, 3 dog) at each image's original size."""
    tf = norm_tf(seg_size)
    out = []
    for i in range(0, len(imgs), batch_size):
        chunk = imgs[i:i + batch_size]
        x = torch.stack([tf(im) for im in chunk]).to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = seg_model(pixel_values=x).logits
            logits = logits + torch.flip(seg_model(pixel_values=torch.flip(x, dims=[3])).logits, dims=[3])  # flip TTA
        for im, lg in zip(chunk, logits.float()):
            lg = F.interpolate(lg[None], size=(im.height, im.width), mode="bilinear", align_corners=False)
            out.append(lg[0].argmax(0).byte().cpu().numpy())
    return out

def foreground_from_classmap(class_map, species):
    """Pixels of the requested animal; falls back to any animal pixel, then to the whole image."""
    m = class_map == SEG_CLASSES.index(species)
    if m.sum() < 50:
        m = class_map > 0
    if m.sum() < 50:
        m = np.ones_like(class_map, dtype=bool)
    return m

def species_cross_check(species, conf, class_map, min_conf=0.60):
    """Integration of stage 1 and segmentation: if the classifier is unsure (prob < min_conf), use the animal that
    covers most pixels of the segmentation mask instead."""
    if conf >= min_conf:
        return species
    fg = class_map[class_map > 0]
    return SEG_CLASSES[int(np.bincount(fg, minlength=len(SEG_CLASSES))[1:].argmax()) + 1] if fg.size else species

# ---------- YOLO bird detector ----------
def load_yolo(path):
    ensure_package("ultralytics")
    from ultralytics import YOLO
    return YOLO(str(path))

def detect_birds(yolo, imgs, conf=0.01):
    """Best box per image as (x1, y1, x2, y2, score) or None."""
    res = yolo.predict([np.array(im)[:, :, ::-1] for im in imgs], conf=conf, verbose=False,
                       device=0 if DEVICE.type == "cuda" else "cpu")
    out = []
    for r in res:
        if r.boxes is None or len(r.boxes) == 0:
            out.append(None); continue
        b = r.boxes
        j = int(b.conf.argmax())
        x1, y1, x2, y2 = b.xyxy[j].tolist()
        out.append((x1, y1, x2, y2, float(b.conf[j])))
    return out

# ---------- few-shot embedding network (birds) ----------
class EmbeddingNet(nn.Module):
    def __init__(self, backbone, pretrained, img_size, emb_dim, freeze_blocks=0):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, img_size=img_size)
        self.head = nn.Sequential(nn.Linear(self.backbone.num_features, emb_dim), nn.BatchNorm1d(emb_dim))
        if freeze_blocks > 0:
            for name, p in self.backbone.named_parameters():
                if name.startswith(("patch_embed", "cls_token", "pos_embed", "reg_token")) or \
                        any(name.startswith(f"blocks.{i}.") for i in range(freeze_blocks)):
                    p.requires_grad = False

    def forward(self, x, use_head=True):
        f = self.backbone(x)
        return F.normalize(self.head(f) if use_head else f, dim=-1)

# ---------- few-shot network written from scratch (no pretrained weights) ----------
class ResBlock(nn.Module):
    # one ResNet-12 block: 3 conv layers with a shortcut, then max-pool to halve the size
    def __init__(self, cin, cout, drop=0.0):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.1),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.act, self.pool, self.drop = nn.LeakyReLU(0.1), nn.MaxPool2d(2), nn.Dropout(drop)

    def forward(self, x):
        out = self.act(self.convs(x) + self.shortcut(x))
        return self.drop(self.pool(out))

class ScratchFewShotNet(nn.Module):
    # ResNet-12 (4 blocks) -> global average pooling -> linear projection -> L2-normalised embedding
    def __init__(self, emb_dim=512, widths=(64, 160, 320, 640), drop=0.1):
        super().__init__()
        layers, cin = [], 3
        for w in widths:
            layers.append(ResBlock(cin, w, drop))
            cin = w
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(cin, emb_dim), nn.BatchNorm1d(emb_dim))
        # mean embedding of the training images; subtracting it before normalising ("centering") helps few-shot
        self.register_buffer("center", torch.zeros(emb_dim))
        for m in self.modules():   # standard He init, everything starts from random weights
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")

    def forward(self, x, use_head=True):
        f = F.adaptive_avg_pool2d(self.backbone(x), 1).flatten(1)
        if not use_head:
            return F.normalize(f, dim=-1)
        e = F.normalize(self.head(f), dim=-1)
        return F.normalize(e - self.center, dim=-1)

def load_fewshot(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("arch") == "resnet12_scratch":
        m = ScratchFewShotNet(ck["emb_dim"], tuple(ck["widths"]))
        m.load_state_dict(ck["state_dict"], strict="center" in ck["state_dict"])   # first scratch models had no center
    else:   # older models (v1 / v2 with the DINOv2 backbone)
        m = EmbeddingNet(ck["backbone"], False, ck["img_size"], ck["emb_dim"])
        m.load_state_dict(ck["state_dict"])
    m.eval().to(DEVICE)
    return m, ck

def fewshot_input(img, mode, box=None, mask=None, margin=0.1, seg_crop=True):
    """Builds the few-shot model input: 'crop' -> detected/GT box crop, 'seg' -> black-background image cropped around the bird."""
    if mode == "crop":
        img = crop_with_margin(img, box, margin) if box is not None else img
    else:
        if mask is not None:   # v2 models: cropped around the bird; v1 models: full black-background image
            img = segmented_crop(img, mask) if seg_crop else apply_mask(img, mask)
    return pad_to_square(img)

def bird_scores(emb, ck):
    """Similarity of embeddings to every bird class: cosine to the class prototypes, averaged with the cosine to the
    trained classifier (ArcFace) weights when the notebook found that fusion more accurate."""
    s = emb @ ck["prototypes"].t()
    if ck.get("score_mode") == "proto+classifier" and ck.get("class_weights") is not None:
        s = (s + emb @ F.normalize(ck["class_weights"].float(), dim=-1).t()) / 2
    return s

@torch.no_grad()
def embed_images(model, img_size, imgs, batch_size=64, tta=True):
    tf = norm_tf(img_size)
    embs = []
    for i in range(0, len(imgs), batch_size):
        x = torch.stack([tf(im) for im in imgs[i:i + batch_size]]).to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            e = model(x).float()
            if tta:
                e = e + model(torch.flip(x, dims=[3])).float()
        embs.append(F.normalize(e, dim=-1).cpu())
    return torch.cat(embs) if embs else torch.zeros(0)

# ---------- cat/dog breed classifier ----------
def load_catdog(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = timm.create_model(ck["backbone"], pretrained=False, num_classes=len(ck["classes"]), img_size=ck["img_size"])
    m.load_state_dict(ck["state_dict"]); m.eval().to(DEVICE)
    return m, ck

@torch.no_grad()
def predict_catdog(model, ck, imgs, species_list=None, batch_size=32):
    """Breed probabilities; if species are given, only that species' breeds can be predicted."""
    tf = norm_tf(ck["img_size"])
    cls_sp = np.array(ck["class_species"])
    probs = []
    for i in range(0, len(imgs), batch_size):
        x = torch.stack([tf(pad_to_square(im)) for im in imgs[i:i + batch_size]]).to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            lg = (model(x).float() + model(torch.flip(x, dims=[3])).float()) / 2
        probs.append(lg.softmax(1).cpu().numpy())
    probs = np.concatenate(probs) if probs else np.zeros((0, len(ck["classes"])))
    if species_list is not None:
        for j, sp in enumerate(species_list):
            probs[j, cls_sp != sp] = 0
            probs[j] /= probs[j].sum() + 1e-12
    return probs

REQUIRED = {"stage-1 classifier": ["stage1_classifier.pt"], "segmentation": ["segmentation_segformer.pt"],
            "bird detector": ["bird_detector_yolo.pt"],
            "bird few-shot (crop, all classes)": ["bird_fewshot_crop_all.pt", "bird_fewshot_crop_base.pt"],
            "bird few-shot (seg, all classes)": ["bird_fewshot_seg_all.pt", "bird_fewshot_seg_base.pt"],
            "bird few-shot (crop, unseen)": ["bird_fewshot_crop_base.pt", "bird_fewshot_crop_all.pt"],
            "bird few-shot (seg, unseen)": ["bird_fewshot_seg_base.pt", "bird_fewshot_seg_all.pt"],
            "cat/dog classifier (seg)": ["catdog_classifier_seg.pt"], "cat/dog classifier (orig)": ["catdog_classifier_orig.pt"],
            "no-match thresholds": ["bird_fewshot_thresholds.json"]}
paths = {k: find_model(*v) for k, v in REQUIRED.items()}
for k, p in paths.items():
    print(f"{'OK     ' if p else 'MISSING'} {k:36s} {p if p else '-> ' + REQUIRED[k][0]}")
missing = [REQUIRED[k][0] for k, p in paths.items() if p is None and k != "cat/dog classifier (orig)"]
assert not missing, f"Copy these files into {MODELS_DIR}: {missing}"

t0 = time.time()
stage1, stage1_tf, stage1_classes = load_stage1(paths["stage-1 classifier"])
seg_model, seg_size = load_segformer(paths["segmentation"])
yolo = load_yolo(paths["bird detector"])
bird_crop, ck_crop = load_fewshot(paths["bird few-shot (crop, all classes)"])
bird_seg, ck_seg = load_fewshot(paths["bird few-shot (seg, all classes)"])
unseen_crop, ck_ucrop = load_fewshot(paths["bird few-shot (crop, unseen)"])
unseen_seg, ck_useg = load_fewshot(paths["bird few-shot (seg, unseen)"])
catdog, ck_catdog = load_catdog(paths["cat/dog classifier (seg)"])
catdog_orig, ck_catdog_orig = load_catdog(paths["cat/dog classifier (orig)"]) if paths["cat/dog classifier (orig)"] else (None, None)
THRESHOLD = json.load(open(paths["no-match thresholds"])).get("fused", {}).get("threshold", ck_ucrop.get("threshold", 0.5))
UNSEEN_EMBEDDING = "own few-shot model"
UNSEEN_SETS = [(unseen_crop, unseen_seg, ck_ucrop["img_size"], ck_ucrop["crop_margin"], ck_useg.get("seg_crop", False))]   # (crop model, seg model, size, margin, cropped seg input)
matcher_path = find_model("unseen_matcher.json")            # written by notebook 07 (fine-tuned / pretrained / ensemble)
if matcher_path:
    matcher = json.load(open(matcher_path))
    variant, pre_path = matcher["variant"], find_model("unseen_pretrained_dinov2.pt")
    if variant in ("pretrained", "ensemble") and pre_path:
        ck_pre = torch.load(pre_path, map_location="cpu", weights_only=False)
        pre = timm.create_model(ck_pre["backbone"], pretrained=False, num_classes=0, img_size=ck_pre["img_size"])
        pre.load_state_dict(ck_pre["state_dict"])
        class _Embedder(nn.Module):
            def __init__(self, b): super().__init__(); self.b = b
            def forward(self, x): return F.normalize(self.b(x), dim=-1)
        pre_emb = _Embedder(pre).eval().to(DEVICE)
        pre_set = (pre_emb, pre_emb, ck_pre["img_size"], ck_pre["crop_margin"], ck_pre.get("seg_crop", False))
        UNSEEN_SETS = [pre_set] if variant == "pretrained" else UNSEEN_SETS + [pre_set]
        UNSEEN_EMBEDDING, THRESHOLD = variant, matcher["threshold"]
    elif variant in ("pretrained", "ensemble"):
        print(f"WARNING: unseen_matcher.json says '{variant}' but unseen_pretrained_dinov2.pt is missing -> using our own few-shot models")
    else:   # our own few-shot models (from scratch)
        THRESHOLD = matcher["threshold"]
BIRD_CLASSES = ck_crop["proto_classes"]
print(f"all models loaded in {time.time() - t0:.0f}s | unseen-bird embedding: {UNSEEN_EMBEDDING} | no-match threshold {THRESHOLD:.3f}")

DETECTION_MIN_CONF = 0.25

@torch.no_grad()
def run_pipeline(path, out_dir):
    t0 = time.time(); img = load_rgb(path); stem = Path(path).stem
    species, sp_conf = predict_stage1(stage1, stage1_tf, stage1_classes, img)
    class_map = predict_seg_masks(seg_model, seg_size, [img])[0]
    species = species_cross_check(species, sp_conf, class_map)
    Image.fromarray(colorize_mask(class_map)).save(out_dir / f"{stem}_segmentation.png")
    out = {"image": Path(path).name, "species": species, "species_conf": round(sp_conf, 4)}
    if species == "bird":
        det = detect_birds(yolo, [img])[0]
        box = det[:4] if det is not None and det[4] >= DETECTION_MIN_CONF else None
        x_crop = fewshot_input(img, "crop", box=box, margin=ck_crop["crop_margin"])
        x_seg = fewshot_input(img, "seg", mask=foreground_from_classmap(class_map, "bird"), seg_crop=ck_seg.get("seg_crop", False))
        s_det = bird_scores(embed_images(bird_crop, ck_crop["img_size"], [x_crop]), ck_crop)[0]
        s_seg = bird_scores(embed_images(bird_seg, ck_seg["img_size"], [x_seg]), ck_seg)[0]
        s_fused = (s_det + s_seg) / 2
        out.update(subclass=BIRD_CLASSES[int(s_fused.argmax())], subclass_detection=BIRD_CLASSES[int(s_det.argmax())],
                   subclass_segmentation=BIRD_CLASSES[int(s_seg.argmax())])
        lines = ["bird", out["subclass"], f"detection_based: {out['subclass_detection']}",
                 f"segmentation_based: {out['subclass_segmentation']}"]
        vis = img.copy(); d = ImageDraw.Draw(vis)
        if det is not None:
            d.rectangle(det[:4], outline=(255, 0, 0), width=max(2, img.width // 150))
            d.text((det[0] + 4, max(0, det[1] - 14)), f"bird {det[4]:.2f} | {out['subclass_detection']}", fill=(255, 0, 0))
        else:
            d.text((5, 5), "no bird detected", fill=(255, 0, 0))
        vis.save(out_dir / f"{stem}_detection.jpg", quality=95)
    else:
        fg = foreground_from_classmap(class_map, species)
        x_seg = segmented_crop(img, fg) if ck_catdog.get("seg_crop") else apply_mask(img, fg)   # same input as in training
        probs = predict_catdog(catdog, ck_catdog, [x_seg], [species])[0]
        out.update(subclass=ck_catdog["classes"][int(probs.argmax())])
        if catdog_orig is not None:
            po = predict_catdog(catdog_orig, ck_catdog_orig, [img], [species])[0]
            out["subclass_original_model"] = ck_catdog_orig["classes"][int(po.argmax())]
            out["subclass_fused_orig_seg"] = ck_catdog["classes"][int((probs + po).argmax())]   # integration of both models
        lines = [species, out["subclass"]]
    (out_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    out["time_ms"] = round(1000 * (time.time() - t0))
    return out

def part1_pipeline():
    out_dir = Path(OUTPUT_DIR) / "pipeline"; out_dir.mkdir(parents=True, exist_ok=True)
    images = list_images(TEST_DIR)
    print(f"PART 1: {len(images)} images in {TEST_DIR}")
    results = []
    for i, p in enumerate(images, 1):
        r = run_pipeline(p, out_dir); results.append(r)
        extra = f"  [detection: {r['subclass_detection']} | segmentation: {r['subclass_segmentation']}]" if r["species"] == "bird" else ""
        print(f"[{i}/{len(images)}] {p.name}: {r['species']} -> {r['subclass']}{extra}  ({r['time_ms']} ms)")
    if results:
        pd.DataFrame(results).to_csv(out_dir / "predictions.csv", index=False)
        print("outputs written to", out_dir)
        n, src = min(len(results), 12), {p.name: p for p in images}
        fig, axes = plt.subplots(n, 3, figsize=(12, 3.4 * n), squeeze=False)
        for row, r in zip(axes, results[:n]):
            stem = Path(r["image"]).stem
            row[0].imshow(load_rgb(src[r["image"]]))
            row[0].set_title(f"{r['species']} -> {r['subclass']}", fontsize=9)
            if (out_dir / f"{stem}_detection.jpg").exists():
                row[1].imshow(plt.imread(out_dir / f"{stem}_detection.jpg")); row[1].set_title("detection", fontsize=9)
            row[2].imshow(plt.imread(out_dir / f"{stem}_segmentation.png")); row[2].set_title("segmentation mask", fontsize=9)
            for a in row: a.axis("off")
        plt.tight_layout(); plt.savefig(out_dir / "summary.png", dpi=90)
        plt.show() if SHOW else plt.close()
    return results

@torch.no_grad()
def embed_unseen(paths_):
    imgs = [load_rgb(p) for p in paths_]
    boxes = detect_birds(yolo, imgs)
    maps = predict_seg_masks(seg_model, seg_size, imgs)
    parts, vis = [], None
    for m_crop, m_seg, size, margin, seg_crop in UNSEEN_SETS:      # one set, or two for the ensemble
        crops = [fewshot_input(im, "crop", box=b[:4] if b and b[4] >= 0.1 else None, margin=margin) for im, b in zip(imgs, boxes)]
        segs = [fewshot_input(im, "seg", mask=foreground_from_classmap(cm, "bird"), seg_crop=seg_crop) for im, cm in zip(imgs, maps)]
        e = torch.cat([embed_images(m_crop, size, crops), embed_images(m_seg, size, segs)], dim=1)
        parts.append(F.normalize(e, dim=-1)); vis = vis or crops
    return F.normalize(torch.cat(parts, dim=1), dim=-1), vis   # dot product = mean of all cosine similarities

def part2_unseen_birds():
    anchors = list_images(ANCHOR_DIR)
    gdir = Path(GALLERY_DIR); subdirs = sorted(d for d in gdir.iterdir() if d.is_dir()) if gdir.is_dir() else []
    items = [(p, d.name) for d in subdirs for p in list_images(d)] if subdirs else [(p, p.stem) for p in list_images(gdir)]
    print(f"PART 2: {len(anchors)} anchor image(s), {len(items)} gallery images")
    if not anchors or not items:
        print("put the anchor image in", ANCHOR_DIR, "and the N images in", GALLERY_DIR); return
    out_dir = Path(OUTPUT_DIR) / "unseen_birds"; out_dir.mkdir(parents=True, exist_ok=True)
    e_g, vis_g = embed_unseen([p for p, _ in items])
    for anchor in anchors:                       # works for one or several anchors
        e_a, vis_a = embed_unseen([anchor])
        sims = (e_g @ e_a[0]).numpy()
        table = pd.DataFrame({"image": [p.name for p, _ in items], "category": [c for _, c in items], "similarity": sims.round(4)})
        per_cat = table.groupby("category").similarity.mean().sort_values(ascending=False)
        best_cat, best_sim = per_cat.index[0], float(per_cat.iloc[0])
        decision = best_cat if best_sim >= THRESHOLD else "no match"
        lines = [f"anchor: {anchor.name}", f"result: {decision}", f"best similarity: {best_sim:.4f} ('{best_cat}') | threshold {THRESHOLD:.4f}",
                 "", "similarity per category:"] + [f"  {c}: {s:.4f}" for c, s in per_cat.items()]
        (out_dir / f"{anchor.stem}_result.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        order = np.argsort(-sims); n = len(order) + 1; ncols = min(n, 6); nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3.4 * nrows), squeeze=False)
        for a in axes.ravel(): a.axis("off")
        axes[0, 0].imshow(vis_a[0]); axes[0, 0].set_title(f"ANCHOR\n-> {decision}", fontsize=9, fontweight="bold")
        for k, j in enumerate(order, start=1):
            a = axes.ravel()[k]; a.imshow(vis_g[j])
            a.set_title(f"{items[j][1][:22]}\ncos {sims[j]:.3f}", fontsize=8,
                        color="green" if decision != "no match" and items[j][1] == best_cat else "black")
        plt.tight_layout(); plt.savefig(out_dir / f"{anchor.stem}_result.png", dpi=90)
        plt.show() if SHOW else plt.close()
    print("outputs written to", out_dir)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Discussion test: integrated pipeline (part 1) and unseen-bird matching (part 2)")
    ap.add_argument("--part", choices=["1", "2", "both"], default="both")
    args = ap.parse_args()
    if args.part in ("1", "both"):
        part1_pipeline()
    if args.part in ("2", "both"):
        part2_unseen_birds()
