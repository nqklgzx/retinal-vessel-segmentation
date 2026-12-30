"""Download and verify the 9 frozen checkpoints from GitHub Release (v1.0.0-weights)."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE_BASE = (
    "https://github.com/nqklgzx/retinal-vessel-segmentation/releases/download/v1.0.0-weights"
)

ASSETS = {
    "s42_global512.pt": {
        "rel": "runs/final/s42_global512/last_model.pt",
        "sha256": "016f7551dd5528f71ff28fad421ce1360b85f307f4586168e20dfeed7518e545",
    },
    "s42_full2048.pt": {
        "rel": "runs/final/s42_full2048/last_model.pt",
        "sha256": "6aee408a758f986dcbc9f88e63275c1f952124c05333fde9151b0ebffa8f1cd5",
    },
    "s42_skel2048.pt": {
        "rel": "runs/final/s42_skel2048/last_model.pt",
        "sha256": "57c4e9cd10ebec139a7a03f97752dcdd2bf13cf5497c7e54af7ccfc485529fdb",
    },
    "s43_global512.pt": {
        "rel": "runs/ablation/A3_global_raw_div255_20e1p_s43/last_model.pt",
        "sha256": "3c2d0235b7216419a6af3b1ec65818077e60592fdf8f2b2f691972733456acfe",
    },
    "s43_full2048.pt": {
        "rel": "runs/ablation/A3_full_raw_div255_20e2p_s43/last_model.pt",
        "sha256": "cc10abd7658889b99fe03109b360823b5c9b727de6f0907d6833a41a189e2a99",
    },
    "s43_skel2048.pt": {
        "rel": "runs/ablation/A4_skel_raw_div255_20e2p_s43/last_model.pt",
        "sha256": "4a3d683b06c8a455734807dca23735bc42fc76a89175cf00085e0c6d400f912c",
    },
    "s44_global512.pt": {
        "rel": "runs/final/s44_global512/last_model.pt",
        "sha256": "12bede4f05307cc131770ea516724dd074920f41b4a2c04b989b78af9988eef6",
    },
    "s44_full2048.pt": {
        "rel": "runs/final/s44_full2048/last_model.pt",
        "sha256": "8243030f1009c9034e0ba316dcbc5804657c23476b550451da5dae1c65354248",
    },
    "s44_skel2048.pt": {
        "rel": "runs/final/s44_skel2048/last_model.pt",
        "sha256": "7a92c603e2a1182adc06a0646f57fd9eb03c2f593562ceec0e6ca0bc5a1b91cc",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "retinal-vessel-segmentation-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                print(
                    f"\r  {dst.parent.name}/{dst.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({done * 100 / total:.1f}%)",
                    end="",
                    flush=True,
                )
        print()
    tmp.replace(dst)


def main() -> None:
    p = argparse.ArgumentParser(description="Download 9 frozen FIVES checkpoints from GitHub Release.")
    p.add_argument("--base-url", default=RELEASE_BASE, help="Release download base URL")
    p.add_argument("--check-only", action="store_true", help="Only verify whether all 9 checkpoints exist and match SHA-256")
    p.add_argument("--force", action="store_true", help="Re-download even if local checkpoints already exist")
    args = p.parse_args()

    present = 0
    for asset, info in ASSETS.items():
        dst = ROOT / info["rel"]
        ok = dst.is_file() and sha256_file(dst) == info["sha256"]
        if ok:
            present += 1
        if args.check_only:
            print(f"  [{'OK' if ok else 'MISSING'}] {info['rel']}")
            continue
        if ok and not args.force:
            print(f"[Skip] {info['rel']} (SHA-256 verified)")
            continue
        url = f"{args.base_url.rstrip('/')}/{asset}"
        print(f"[Fetch] {url}")
        download_file(url, dst)
        digest = sha256_file(dst)
        if digest != info["sha256"]:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {asset}: expected {info['sha256']}, got {digest}")
        print(f"  Verified SHA-256 ({digest[:12]}...)")

    if args.check_only:
        print(f"Checkpoints verified: {present}/{len(ASSETS)}")
        raise SystemExit(0 if present == len(ASSETS) else 1)

    print("All 9 frozen checkpoints downloaded and verified.")


if __name__ == "__main__":
    main()
