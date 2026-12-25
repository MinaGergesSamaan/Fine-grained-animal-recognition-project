"""Download trained model weights from a GitHub Release into models/<stage>/.

Uses only the Python standard library. Prefers the GitHub CLI (`gh`) when
available (works seamlessly for private repositories), and falls back to the
GitHub REST API (with GITHUB_TOKEN or GH_TOKEN) or direct download URL.

Usage:
    python download_models.py
    python download_models.py --force
    python download_models.py --tag models-v3 --models-dir models
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

DEFAULT_REPO = "MinaGergesSamaan/Fine-grained-animal-recognition-project"
DEFAULT_TAG = "models-v3"

MODEL_FILES: dict[str, str] = {
    "stage1_classifier.pt": "stage 1/stage1_classifier.pt",
    "bird_detector_yolo.pt": "stage 2 (detection)/bird_detector_yolo.pt",
    "segmentation_segformer.pt": "stage 2 (seg)/segmentation_segformer.pt",
    "segmentation_unetpp_effv2m.pt": "stage 2 (seg)/segmentation_unetpp_effv2m.pt",
    "bird_resnet12_crop_all.pt": "stage 3 (bird)/bird_resnet12_crop_all.pt",
    "bird_resnet12_crop_base.pt": "stage 3 (bird)/bird_resnet12_crop_base.pt",
    "bird_resnet12_seg_all.pt": "stage 3 (bird)/bird_resnet12_seg_all.pt",
    "bird_resnet12_seg_base.pt": "stage 3 (bird)/bird_resnet12_seg_base.pt",
    "bird_resnet12_thresholds.json": "stage 3 (bird)/bird_resnet12_thresholds.json",
    "catdog_orig_eva02_large_f0.pt": "stage 3 (cat-dog)/catdog_orig_eva02_large_f0.pt",
    "catdog_seg_eva02_large_f0.pt": "stage 3 (cat-dog)/catdog_seg_eva02_large_f0.pt",
}


def download_with_gh(repo: str, tag: str, asset_name: str, dst_dir: Path) -> bool:
    """Download a single release asset using `gh release download`."""
    gh = shutil.which("gh")
    if not gh:
        return False
    cmd = [
        gh,
        "release",
        "download",
        tag,
        "--repo",
        repo,
        "--pattern",
        asset_name,
        "--dir",
        str(dst_dir),
        "--clobber",
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"`gh release download` failed for {asset_name} (exit {res.returncode})."
        )
    return True


def fetch_release_assets(repo: str, tag: str, token: str | None) -> dict[str, dict]:
    """Fetch release asset metadata via the GitHub REST API."""
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "download-models-script",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {asset["name"]: asset for asset in data.get("assets", [])}


def stream_download(url: str, dst: Path, headers: dict[str, str]) -> None:
    """Stream an HTTP response to a temporary file and atomically rename."""
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100.0 / total
                    print(
                        f"\r    {downloaded / (1024 ** 2):.1f} / {total / (1024 ** 2):.1f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
        if total:
            print("", flush=True)
        tmp.replace(dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def download_with_urllib(
    repo: str,
    tag: str,
    asset_name: str,
    dst: Path,
    assets: dict[str, dict] | None,
    token: str | None,
) -> None:
    """Download a single release asset via GitHub REST API or direct URL."""
    base_headers = {"User-Agent": "download-models-script"}
    if token and assets and asset_name in assets:
        api_url = assets[asset_name]["url"]
        headers = {
            **base_headers,
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
        }
        stream_download(api_url, dst, headers)
        return

    direct_url = (
        assets[asset_name]["browser_download_url"]
        if assets and asset_name in assets
        else f"https://github.com/{repo}/releases/download/{tag}/{asset_name}"
    )
    stream_download(direct_url, dst, base_headers)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Download trained model weights from a GitHub Release into models/<stage>/."
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo (owner/name)")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="GitHub release tag")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=repo_root / "models",
        help="Destination models root directory (default: ./models)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist and are non-empty",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models_dir: Path = args.models_dir.resolve()
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    # use the GitHub CLI only if it is installed AND logged in, otherwise fall back to the normal download link
    use_gh = shutil.which("gh") is not None and subprocess.run(
        ["gh", "auth", "status"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
    ).returncode == 0

    print(f"Repository : {args.repo}")
    print(f"Release tag: {args.tag}")
    print(f"Target dir : {models_dir}")
    print(f"Downloader : {'gh CLI' if use_gh else ('GitHub REST API (token)' if token else 'direct HTTPS URL')}")

    assets: dict[str, dict] | None = None
    if not use_gh:
        try:
            assets = fetch_release_assets(args.repo, args.tag, token)
        except urllib.error.HTTPError as exc:
            print(
                f"Warning: could not list release metadata via API (HTTP {exc.code}); "
                "falling back to direct release URLs.",
                file=sys.stderr,
            )
        except urllib.error.URLError as exc:
            print(f"Warning: could not reach GitHub API ({exc}); trying direct URLs.", file=sys.stderr)

    downloaded = 0
    skipped = 0

    for asset_name, rel_path in MODEL_FILES.items():
        dst = models_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists() and dst.stat().st_size > 0 and not args.force:
            size_mb = dst.stat().st_size / (1024 ** 2)
            print(f"[SKIP] {rel_path} ({size_mb:.2f} MB already present)")
            skipped += 1
            continue

        print(f"[GET ] {asset_name} -> {rel_path}", flush=True)
        try:
            done = False
            if use_gh:
                try:
                    done = download_with_gh(args.repo, args.tag, asset_name, dst.parent)
                except RuntimeError as exc:
                    print(f"  {exc} Trying the direct link instead.", flush=True)
            if not done:
                download_with_urllib(args.repo, args.tag, asset_name, dst, assets, token)
        except Exception as exc:
            print(f"Error downloading {asset_name}: {exc}", file=sys.stderr)
            if not use_gh and not token:
                print(
                    "Note: for private repositories, authenticate `gh` (`gh auth login`) "
                    "or set GITHUB_TOKEN / GH_TOKEN.",
                    file=sys.stderr,
                )
            return 1

        size_mb = dst.stat().st_size / (1024 ** 2)
        print(f"[DONE] {rel_path} ({size_mb:.2f} MB)", flush=True)
        downloaded += 1

    print(f"\nFinished: {downloaded} downloaded, {skipped} skipped (total {len(MODEL_FILES)} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
