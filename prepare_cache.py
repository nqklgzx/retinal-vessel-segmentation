from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from metrics import _skeleton
from paths import resolve_fives_dir


ROOT = Path(__file__).resolve().parent
FIVES_DIR = resolve_fives_dir()
ORIG_DIR = FIVES_DIR / "train/Original"
GT_DIR = FIVES_DIR / "train/Ground truth"
TRAIN_CSV, VAL_CSV = ROOT / "splits/train_470_oof.csv", ROOT / "splits/val_120.csv"
SIZE = (2048, 2048)
Q33_CUTOFF = 4.123105525970459


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def thin_targets(gt_bin: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    if not gt_bin.any():
        empty = np.zeros_like(gt_bin, dtype=np.uint8)
        return empty, empty.copy()
    gt_t = torch.as_tensor(gt_bin, dtype=torch.float32, device=device).reshape(1, 1, *gt_bin.shape)
    gt_skel = _skeleton(gt_t)[0, 0].cpu().numpy().astype(bool, copy=False)
    distance = cv2.distanceTransform(gt_bin.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ys, xs = np.nonzero(gt_skel)
    radii = distance[ys, xs]
    src = np.ones(gt_bin.shape, dtype=np.uint8)
    src[ys, xs] = 0
    _, labels = cv2.distanceTransformWithLabels(
        src, cv2.DIST_L2, 5, None, None, cv2.DIST_LABEL_PIXEL
    )
    point_labels = labels[ys, xs].astype(np.int32, copy=False)
    label_lookup = np.zeros(int(labels.max()) + 1, dtype=bool)
    label_lookup[point_labels[radii <= Q33_CUTOFF]] = True
    thin_region = gt_bin & label_lookup[labels]
    return thin_region.astype(np.uint8), (thin_region | gt_skel).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute memory-mappable FIVES training caches.")
    parser.add_argument("--variants", nargs="+", choices=("clahe20", "clahe15", "raw"),
                        default=["clahe20", "clahe15"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    train_rows, val_rows = read_rows(TRAIN_CSV), read_rows(VAL_CSV)
    train_names = {row["filename"] for row in train_rows}
    names = list(dict.fromkeys([row["filename"] for row in train_rows + val_rows]))
    if args.limit > 0:
        names = names[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {name: ROOT / "cache" / name for name in ("fov", "gt", "q33", "q33_skel", *args.variants)}
    for folder in out.values():
        folder.mkdir(parents=True, exist_ok=True)
    clahe = {
        "clahe20": cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)),
        "clahe15": cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)),
    }
    started = time.perf_counter()
    for i, filename in enumerate(names, 1):
        stem = Path(filename).stem
        wanted = [out["fov"] / f"{stem}.npy", out["gt"] / f"{stem}.npy"]
        wanted += [out[v] / f"{stem}.npy" for v in args.variants]
        if filename in train_names:
            wanted += [out[k] / f"{stem}.npy" for k in ("q33", "q33_skel")]
        if not all(p.exists() for p in wanted):
            with Image.open(ORIG_DIR / filename) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            with Image.open(GT_DIR / filename) as im:
                gt_u8 = np.asarray(im.convert("L"), dtype=np.uint8)
            if rgb.shape != (*SIZE, 3) or gt_u8.shape != SIZE:
                raise ValueError(f"Unexpected image/mask shape for {filename}: {rgb.shape}, {gt_u8.shape}")
            fov = np.any(rgb != 0, axis=2)
            gt_bin = (gt_u8 > 0) & fov
            base = (("fov", fov), ("gt", gt_bin))
            for key, array in base:
                path = out[key] / f"{stem}.npy"
                if not path.exists():
                    np.save(path, array.astype(np.uint8))
            for variant in args.variants:
                path = out[variant] / f"{stem}.npy"
                if path.exists():
                    continue
                if variant == "raw":
                    result = rgb
                else:
                    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
                    lab[:, :, 0] = clahe[variant].apply(lab[:, :, 0])
                    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                np.save(path, result)
            if filename in train_names:
                qpath, spath = out["q33"] / f"{stem}.npy", out["q33_skel"] / f"{stem}.npy"
                if not qpath.exists() or not spath.exists():
                    q33, q33_skel = thin_targets(gt_bin, device)
                    if not qpath.exists():
                        np.save(qpath, q33)
                    if not spath.exists():
                        np.save(spath, q33_skel)
        if i % 50 == 0 or i == len(names):
            print(f"{i}/{len(names)} images; elapsed {time.perf_counter() - started:.1f}s", flush=True)
    print(f"Completed {len(names)} images in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
