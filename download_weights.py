"""Download and verify the 9 frozen checkpoints from GitHub Release (v1.0.0-weights)."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE_BASE = (
    "https://github.com/nqklgzx/retinal-vessel-segmentation/releases/download/v1.0.0-weights"
)

ASSETS = {
    "fives_frozen_weights_seed42.zip": {
        "sha256": "19da68e9c41673fb0215fdc91d895b79e1a1561e313ffb3044df95c85da2c600",
        "files": [
            "runs/final/s42_global512/last_model.pt",
            "runs/final/s42_full2048/last_model.pt",
            "runs/final/s42_skel2048/last_model.pt",
        ],
    },
    "fives_frozen_weights_seed43.zip": {
        "sha256": "8a8ed77196798b54a604f21063726d728cb39a35c407f31526bfd93fabaa993c",
        "files": [
            "runs/ablation/A3_global_raw_div255_20e1p_s43/last_model.pt",
            "runs/ablation/A3_full_raw_div255_20e2p_s43/last_model.pt",
            "runs/ablation/A4_skel_raw_div255_20e2p_s43/last_model.pt",
        ],
    },
    "fives_frozen_weights_seed44.zip": {
        "sha256": "c2b1e4f25458bc8a51b8c589ca05efc906cd1bc0e4ebc5e73ec9ada0df6c0a07",
        "files": [
            "runs/final/s44_global512/last_model.pt",
            "runs/final/s44_full2048/last_model.pt",
            "runs/final/s44_skel2048/last_model.pt",
        ],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def all_present(files: list[str]) -> bool:
    return all((ROOT / rel).is_file() and (ROOT / rel).stat().st_size > 1_000_000 for rel in files)


def download_asset(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "retinal-vessel-segmentation-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r  Downloading {dst.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
        print()


def main() -> None:
    p = argparse.ArgumentParser(description="Download 9 frozen FIVES checkpoints from GitHub Release.")
    p.add_argument("--base-url", default=RELEASE_BASE, help="Release download base URL")
    p.add_argument("--check-only", action="store_true", help="Only verify whether all 9 checkpoints exist locally")
    p.add_argument("--force", action="store_true", help="Re-download even if local checkpoints already exist")
    args = p.parse_args()

    missing_groups = [name for name, info in ASSETS.items() if args.force or not all_present(info["files"])]
    if args.check_only:
        total = sum(len(info["files"]) for info in ASSETS.values())
        present = sum(1 for info in ASSETS.values() for rel in info["files"] if (ROOT / rel).is_file())
        print(f"Checkpoints present: {present}/{total}")
        raise SystemExit(0 if present == total else 1)

    if not missing_groups:
        print("All 9 frozen checkpoints are already present under runs/. Nothing to download.")
        return

    with tempfile.TemporaryDirectory(prefix="fives_weights_") as tmpdir:
        tmp = Path(tmpdir)
        for name in missing_groups:
            info = ASSETS[name]
            url = f"{args.base_url.rstrip('/')}/{name}"
            zpath = tmp / name
            print(f"[Fetch] {url}")
            download_asset(url, zpath)
            digest = sha256_file(zpath)
            if digest != info["sha256"]:
                raise RuntimeError(f"SHA256 mismatch for {name}: expected {info['sha256']}, got {digest}")
            print(f"  Verified SHA256 ({digest[:12]}...), extracting to {ROOT}")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(ROOT)

    print("All 9 frozen checkpoints downloaded and verified.")


if __name__ == "__main__":
    main()
