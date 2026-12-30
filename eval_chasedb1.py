from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from eval_routing_suite import (METRICS, apply_clahe, fmt3, load_models, mean, predict_probability,
                                save_case_figure, write_csv)
from metrics import evaluate_mask, precompute_gt_cache
from routing import mask_anatomy_routed, mask_single
from paths import resolve_chasedb1_dir

DEFAULT_CHASE = resolve_chasedb1_dir()
SYSTEMS = ("E_global", "E_full", "Base_dual", "Routed_3Exp")


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8) > 0


def summarize(rows: list[dict]) -> list[dict]:
    keys = sorted({(r["mode"], r["system"], r["gt_observer"]) for r in rows})
    result = []
    for mode, system, observer in keys:
        group = [r for r in rows if (r["mode"], r["system"], r["gt_observer"]) == (mode, system, observer)]
        model_rows = [r for r in group if r["seed"] != "human"]
        seeds = sorted({r["seed"] for r in model_rows})
        row = {"mode": mode, "system": system, "gt_observer": observer, "images": len(group), "seed_count": len(seeds)}
        for metric in METRICS:
            by_seed = [mean([r[metric] for r in model_rows if r["seed"] == seed]) for seed in seeds]
            by_seed = [x for x in by_seed if x is not None]
            if seeds:
                row[metric + "_mean"] = mean(by_seed)
                row[metric + "_std"] = float(np.std(by_seed, ddof=1)) if len(by_seed) > 1 else 0.0 if by_seed else None
            else:
                vals = [r[metric] for r in group]
                row[metric + "_mean"] = mean(vals)
                valid = [float(x) for x in vals if x is not None]
                row[metric + "_std"] = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0 if valid else None
        result.append(row)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-shot multi-seed validation on CHASE_DB1.")
    p.add_argument("--chase-dir", type=Path, default=DEFAULT_CHASE)
    for arg in ("global", "full", "expert3"):
        p.add_argument(f"--{arg}-ckpts", nargs="+", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--alpha", type=float, default=0.25); p.add_argument("--tau", type=float, default=0.50)
    p.add_argument("--r-conn", type=int, default=1); p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0); args = p.parse_args()
    if not (len(args.global_ckpts) == len(args.full_ckpts) == len(args.expert3_ckpts) == len(args.seeds)):
        p.error("checkpoint list lengths must match --seeds")
    if args.r_conn < 0 or args.limit < 0: p.error("r-conn and limit must be nonnegative")
    files = sorted(args.chase_dir.glob("Image_*.jpg"))
    if len(files) != 28: p.error(f"expected 28 Image_*.jpg files in {args.chase_dir}, found {len(files)}")
    if args.limit: files = files[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    triples, configs = [], []
    for paths, expert in ((args.global_ckpts, "global512"), (args.full_ckpts, "full2048"), (args.expert3_ckpts, "expert3")):
        models, cfgs = load_models(paths, expert, device); triples.append(models); configs.extend(cfgs)
    variants = {(c["clahe"], c["norm"]) for c in configs}
    if len(variants) != 1: p.error("all checkpoints must share clahe and norm configuration")
    clahe, norm = next(iter(variants)); args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, case_data = [], {}
    for image_path in files:
        filename = image_path.name; stem = image_path.stem
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        if rgb.shape != (960, 999, 3): raise ValueError(f"unexpected native CHASE_DB1 size for {filename}: {rgb.shape}")
        gt1, gt2 = read_mask(args.chase_dir / f"{stem}_1stHO.png"), read_mask(args.chase_dir / f"{stem}_2ndHO.png")
        if gt1.shape != (h, w) or gt2.shape != (h, w): raise ValueError(f"native image/GT shape mismatch for {stem}")
        ones = np.ones((h, w), dtype=bool)
        caches = {"1stHO": precompute_gt_cache(gt1, device), "2ndHO": precompute_gt_cache(gt2, device)}
        if image_path in files[:2]: case_data[stem] = (rgb, gt1, None)
        for observer, pred in (("2ndHO", gt1), ("1stHO", gt2)):
            result = evaluate_mask(pred, caches[observer], device)
            rows.append({"mode": "human", "seed": "human", "system": "Human_1st_vs_2nd",
                         "filename": filename, "gt_observer": observer, **result})
        for mode in ("native", "fov_matched"):
            work = rgb if mode == "native" else cv2.resize(rgb, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            working_fov = work.max(axis=2) > 5
            proc = apply_clahe(work, clahe)
            for si, seed in enumerate(args.seeds):
                probs = []
                for role in range(3):
                    pred = predict_probability(triples[role][si], proc, norm, device, role == 0)
                    pred[~working_fov] = 0
                    if mode == "fov_matched": pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
                    pred[rgb.max(axis=2) <= 5] = 0
                    probs.append(pred.astype(np.float32, copy=False))
                pg, pf, pe = probs
                masks = {"E_global": mask_single(pg, ones), "E_full": mask_single(pf, ones),
                         "Base_dual": mask_anatomy_routed(pg, pf, pe, ones, args.alpha, None, None),
                         "Routed_3Exp": mask_anatomy_routed(pg, pf, pe, ones, args.alpha, args.tau, args.r_conn)}
                for system, mask in masks.items():
                    for observer, cache in caches.items():
                        rows.append({"mode": mode, "seed": seed, "system": system, "filename": filename,
                                     "gt_observer": observer, **evaluate_mask(mask, cache, device)})
                if mode == "fov_matched" and si == 0 and stem in case_data:
                    case_data[stem] = (rgb, gt1, (masks["E_full"], masks["Routed_3Exp"], probs))
    write_csv(args.out_dir / "chasedb1_per_image.csv", rows)
    write_csv(args.out_dir / "chasedb1_summary.csv", summarize(rows))
    cases_dir = args.out_dir / "chasedb1_cases"; cases_dir.mkdir(parents=True, exist_ok=True)
    for stem in sorted(case_data)[:2]:
        rgb, gt, payload = case_data[stem]
        if payload is None: continue
        full, routed, probs = payload; cache = precompute_gt_cache(gt, device)
        fs, rs = evaluate_mask(full, cache, device), evaluate_mask(routed, cache, device)
        work = apply_clahe(rgb, clahe)
        save_case_figure(cases_dir / f"{stem}_fov_matched.png", work, gt, full, routed,
                         f"CHASE_DB1 {stem} · fov_matched · 1stHO | E_full Dice/clDice={fmt3(fs['dice'])}/{fmt3(fs['cldice'])} | Routed={fmt3(rs['dice'])}/{fmt3(rs['cldice'])}")


if __name__ == "__main__":
    main()
