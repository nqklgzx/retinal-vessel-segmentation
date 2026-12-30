from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
import torch

from metrics import _skeleton, evaluate_mask, load_fov_gt, precompute_gt_cache
from routing import mask_anatomy_routed, mask_or, mask_single
from train_expert import image_tensor, model_amp

METRICS = ("dice", "cldice", "sensitivity", "precision", "iou", "q33_0px", "q33_1px", "q33_8n")
MORPH = ("area_density_pct", "mean_diameter_px", "median_diameter_px", "bifurcation_count", "connected_components")
SYSTEMS = ("E_global", "E_full", "Naive_OR", "Base_dual", "Routed_no_gate", "Routed_3Exp")
PATCH, STRIDE = 512, 256


def read_metadata(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"filename", "disease_code", "IC", "Blur", "LC"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"metadata CSV requires columns: {', '.join(sorted(required))}")
        rows = {r["filename"]: r for r in reader}
    if not rows:
        raise ValueError("metadata CSV contains no images")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def apply_clahe(rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return rgb.copy()
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=float(mode), tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def load_models(paths: list[Path], expected: str, device: torch.device) -> tuple[list[torch.nn.Module], list[dict]]:
    models, configs = [], []
    for path in paths:
        ckpt = torch.load(path, map_location=device)
        config = ckpt.get("config", {})
        if config.get("expert") != expected and not (expected == "expert3" and config.get("expert") in ("skel2048", "thin2048")):
            raise ValueError(f"{path} config expert {config.get('expert')!r} does not match {expected}")
        if config.get("clahe") not in ("2.0", "1.5", "none") or config.get("norm") not in ("div255", "imagenet"):
            raise ValueError(f"{path} must contain supported config clahe and norm values")
        model = smp.Unet(encoder_name="resnet34", encoder_depth=5, encoder_weights=None,
                         decoder_use_batchnorm=True, decoder_channels=(256, 128, 64, 32, 16),
                         in_channels=3, classes=1).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        models.append(model)
        configs.append(config)
    return models, configs


def predict_probability(model: torch.nn.Module, rgb: np.ndarray, norm: str,
                        device: torch.device, global_scale: bool) -> np.ndarray:
    h, w = rgb.shape[:2]
    model.eval()
    with torch.inference_mode():
        if global_scale:
            small = cv2.resize(rgb, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
            x = image_tensor(small, norm).unsqueeze(0).to(device)
            with model_amp(device):
                p = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
            return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        ph = max(PATCH, PATCH + math.ceil(max(0, h - PATCH) / STRIDE) * STRIDE)
        pw = max(PATCH, PATCH + math.ceil(max(0, w - PATCH) / STRIDE) * STRIDE)
        padded = cv2.copyMakeBorder(rgb, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT_101)
        positions = [(y, x) for y in range(0, ph - PATCH + 1, STRIDE)
                     for x in range(0, pw - PATCH + 1, STRIDE)]
        total, count = np.zeros((ph, pw), np.float32), np.zeros((ph, pw), np.float32)
        for start in range(0, len(positions), 8):
            pos = positions[start:start + 8]
            batch = [image_tensor(padded[y:y + PATCH, x:x + PATCH], norm) for y, x in pos]
            with model_amp(device):
                probs = torch.sigmoid(model(torch.stack(batch).to(device)))[:, 0].float().cpu().numpy()
            for p, (y, x) in zip(probs, pos):
                total[y:y + PATCH, x:x + PATCH] += p
                count[y:y + PATCH, x:x + PATCH] += 1
        return (total[:h, :w] / np.maximum(count[:h, :w], 1)).astype(np.float32)


def compute_morphology(mask: np.ndarray, fov: np.ndarray, device: torch.device) -> dict:
    mask = np.asarray(mask, dtype=bool) & np.asarray(fov, dtype=bool)
    area = 100.0 * int(mask.sum()) / max(int(fov.sum()), 1)
    if not mask.any():
        return dict(zip(MORPH, (area, 0.0, 0.0, 0, 0)))
    skel = _skeleton(torch.as_tensor(mask, dtype=torch.float32, device=device)[None, None])[0, 0].cpu().numpy().astype(bool)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    diam = 2.0 * dist[skel] if skel.any() else np.array([], dtype=np.float32)
    kernel = np.ones((3, 3), dtype=np.uint8); kernel[1, 1] = 0
    nbrs = cv2.filter2D(skel.astype(np.float32), cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    branch = (skel & (nbrs >= 3)).astype(np.uint8)
    bifurcations = cv2.connectedComponents(branch, connectivity=8)[0] - 1 if branch.any() else 0
    components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1
    return {"area_density_pct": area, "mean_diameter_px": float(diam.mean()) if diam.size else 0.0,
            "median_diameter_px": float(np.median(diam)) if diam.size else 0.0,
            "bifurcation_count": int(bifurcations), "connected_components": int(components)}


def summarize_seed(rows: list[dict]) -> list[dict]:
    seeds = sorted({r["seed"] for r in rows})
    out = []
    for seed in seeds:
        for system in SYSTEMS:
            subset = [r for r in rows if r["seed"] == seed and r["system"] == system and not r["empty_gt"]]
            row = {"seed": seed, "system": system, "images_nonempty_gt": len(subset)}
            for m in METRICS: row[m] = mean([r[m] for r in subset])
            allrows = [r for r in rows if r["seed"] == seed and r["system"] == system]
            row.update(total_fp=sum(r["fp"] for r in allrows), empty_gt_fp=sum(r["fp"] for r in allrows if r["empty_gt"]))
            out.append(row)
    return out


def mean(values: list) -> float | None:
    valid = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return float(np.mean(valid)) if valid else None


def multiseed_summary(seed_rows: list[dict]) -> list[dict]:
    result = []
    for system in SYSTEMS:
        sr = [r for r in seed_rows if r["system"] == system]
        row = {"system": system}
        for m in METRICS:
            vals = [r[m] for r in sr if r[m] is not None]
            row[m + "_mean"] = mean(vals); row[m + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0 if vals else None
        for m in ("dice", "cldice", "precision", "q33_8n"):
            paired = [(r[m], next((q[m] for q in seed_rows if q["seed"] == r["seed"] and q["system"] == "E_full"), None)) for r in sr]
            delta = [a - b for a, b in paired if a is not None and b is not None]
            row[m + "_delta_vs_E_full_mean"] = mean(delta)
            row[m + "_delta_vs_E_full_std"] = float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0 if delta else None
        result.append(row)
    return result


def subgroup_summary(rows: list[dict]) -> list[dict]:
    result = []
    dimensions = [("disease_code", x) for x in ("A", "D", "G", "N")]
    dimensions += [(key, str(v)) for key in ("IC", "Blur", "LC") for v in (0, 1)]
    for key, value in dimensions:
        for system in ("E_global", "E_full", "Base_dual", "Routed_3Exp"):
            by_seed = []
            for seed in sorted({r["seed"] for r in rows}):
                selected = [r for r in rows if r["seed"] == seed and r["system"] == system and str(r.get(key)) == value and not r["empty_gt"]]
                if selected: by_seed.append({m: mean([r[m] for r in selected]) for m in METRICS})
            row = {"subgroup": key, "value": value, "system": system, "seed_count": len(by_seed)}
            for m in METRICS:
                vals = [x[m] for x in by_seed if x[m] is not None]
                row[m + "_mean"] = mean(vals); row[m + "_seed_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0 if vals else None
            result.append(row)
    return result


def morphology_summary(rows: list[dict]) -> list[dict]:
    result = []
    for group, value in [("overall", "all")] + [("disease_code", x) for x in ("A", "D", "G", "N")]:
        chosen = [r for r in rows if group == "overall" or r.get(group) == value]
        refs = {(r["seed"], r["filename"]): r for r in chosen if r["system"] == "GT"}
        for system in ("GT", "E_full", "Routed_3Exp"):
            subset = [r for r in chosen if r["system"] == system]
            for metric in MORPH:
                vals, errors, rels = [], [], []
                for r in subset:
                    ref = refs[(r["seed"], r["filename"])][metric]; val = r[metric]
                    vals.append(val)
                    if system == "GT": errors.append(0.0); rels.append(0.0)
                    else:
                        errors.append(abs(val - ref))
                        if ref != 0: rels.append(100.0 * abs(val - ref) / abs(ref))
                result.append({"group": group, "value": value, "system": system, "metric": metric,
                               "mean_val": mean(vals), "MAE_vs_GT": mean(errors), "rel_err_pct_vs_GT": mean(rels)})
    return result


def error_overlay(rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = (rgb.astype(np.float32) * 0.24).astype(np.uint8)
    tp, fp, fn = pred & gt, pred & ~gt, ~pred & gt
    out[tp] = (25, 220, 80); out[fp] = (245, 55, 45); out[fn] = (40, 115, 255)
    return out


def fmt3(v: float | None) -> str:
    return "N/A" if v is None else f"{v:.3f}"


def save_case_figure(path: Path, rgb: np.ndarray, gt: np.ndarray, full: np.ndarray, routed: np.ndarray,
                     title: str) -> None:
    panels = [rgb, gt.astype(np.uint8) * 255, error_overlay(rgb, gt, full), error_overlay(rgb, gt, routed)]
    labels = ["CLAHE Original", "Ground Truth", "E_full Error Map", "3-Expert Routed Error Map"]
    h, w = gt.shape
    rescued = routed & gt & ~full
    disagreement = (full ^ gt) | (routed ^ gt)
    focus = rescued if rescued.sum() >= 200 and (routed & gt).sum() > (full & gt).sum() else disagreement
    if focus.any():
        cy, cx = np.mean(np.nonzero(focus), axis=1).astype(int)
    else:
        cy, cx = h // 2, w // 2
    crop = min(512, h, w)
    y0 = min(max(0, int(cy) - crop // 2), max(0, h - crop))
    x0 = min(max(0, int(cx) - crop // 2), max(0, w - crop))
    y1, x1 = y0 + crop, x0 + crop
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    fig.suptitle(title, fontsize=12)
    for i, (ax, arr, label) in enumerate(zip(axes[0], panels, labels)):
        ax.imshow(arr, cmap="gray" if i == 1 else None); ax.set_title(label); ax.axis("off")
        axes[1, i].imshow(arr[y0:y1, x0:x1], cmap="gray" if i == 1 else None); axes[1, i].set_title(label + " · zoom"); axes[1, i].axis("off")
    fig.savefig(path, dpi=160); plt.close(fig)


def select_cases(candidates: list[dict], limit: int) -> list[dict]:
    chosen = []
    for disease in ("G", "D", "A"):
        group = [r for r in candidates if r["disease_code"] == disease]
        if group: chosen.append((min(group, key=lambda r: r["routed_dice"]), "worst_" + disease))
    empties = [r for r in candidates if r["empty_gt"]]
    quality = [r for r in candidates if r["LC"] == "0" or r["Blur"] == "0"]
    group = empties or quality
    if group: chosen.append((min(group, key=lambda r: r["routed_dice"]), "empty_gt" if empties else "low_quality"))
    gains = sorted(candidates, key=lambda r: max((v for v in (r["cldice_gain"], r["q33_8n_gain"]) if v is not None), default=-math.inf), reverse=True)
    chosen.extend((r, "largest_routing_gain") for r in gains if all(r["filename"] != x[0]["filename"] for x in chosen))
    unique = []
    for row, reason in chosen:
        if all(row["filename"] != old[0]["filename"] for old in unique): unique.append((row, reason))
    return [{**r, "case_reason": reason} for r, reason in unique[:max(0, limit)]]


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate frozen multi-seed FIVES experts and routed systems.")
    for arg in ("global", "full", "expert3"):
        p.add_argument(f"--{arg}-ckpts", nargs="+", type=Path, required=True)
    p.add_argument("--meta-csv", type=Path, required=True); p.add_argument("--orig-dir", type=Path, required=True)
    p.add_argument("--gt-dir", type=Path, required=True); p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--alpha", type=float, default=0.25); p.add_argument("--tau", type=float, default=0.50)
    p.add_argument("--r-conn", type=int, default=1); p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--confirm-frozen", action="store_true"); p.add_argument("--export-cases", type=int, default=6)
    p.add_argument("--limit", type=int, default=0); args = p.parse_args()
    if any("test" in str(x).lower() for x in (args.orig_dir, args.gt_dir)) and not args.confirm_frozen:
        p.error("paths containing 'test' require --confirm-frozen")
    if not (len(args.global_ckpts) == len(args.full_ckpts) == len(args.expert3_ckpts) == len(args.seeds)):
        p.error("checkpoint list lengths must match --seeds")
    if args.r_conn < 0 or args.limit < 0 or args.export_cases < 0: p.error("r-conn, limit and export-cases must be nonnegative")
    metadata = read_metadata(args.meta_csv); filenames = list(metadata)
    if args.limit: filenames = filenames[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    triples, preproc = [], []
    for paths, expert in ((args.global_ckpts, "global512"), (args.full_ckpts, "full2048"), (args.expert3_ckpts, "expert3")):
        models, configs = load_models(paths, expert, device); triples.append(models); preproc.extend(configs)
    variants = {(c["clahe"], c["norm"]) for c in preproc}
    if len(variants) != 1: p.error("all checkpoints must share clahe and norm configuration")
    clahe, norm = next(iter(variants)); args.out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, morph_rows, case_candidates = [], [], []
    for filename in filenames:
        if filename not in metadata: raise ValueError(f"missing metadata for {filename}")
        fov, gt = load_fov_gt(filename, args.orig_dir, args.gt_dir)
        rgb = read_rgb(args.orig_dir / filename)
        if rgb.shape[:2] != gt.shape: raise ValueError(f"image shape mismatch for {filename}")
        proc = apply_clahe(rgb, clahe); cache = precompute_gt_cache(gt, device)
        meta = metadata[filename]; gt_morph = compute_morphology(gt, fov, device)
        for si, seed in enumerate(args.seeds):
            pg = predict_probability(triples[0][si], proc, norm, device, True); pg[~fov] = 0
            pf = predict_probability(triples[1][si], proc, norm, device, False); pf[~fov] = 0
            pe = predict_probability(triples[2][si], proc, norm, device, False); pe[~fov] = 0
            masks = {"E_global": mask_single(pg, fov), "E_full": mask_single(pf, fov),
                     "Naive_OR": mask_or(pf, pe, fov),
                     "Base_dual": mask_anatomy_routed(pg, pf, pe, fov, args.alpha, None, None),
                     "Routed_no_gate": mask_anatomy_routed(pg, pf, pe, fov, args.alpha, args.tau, None),
                     "Routed_3Exp": mask_anatomy_routed(pg, pf, pe, fov, args.alpha, args.tau, args.r_conn)}
            current = {}
            for system, mask in masks.items():
                result = evaluate_mask(mask, cache, device); current[system] = result
                metric_rows.append({"seed": seed, "system": system, "filename": filename, **meta, **result})
            for system, mask in (("GT", gt), ("E_full", masks["E_full"]), ("Routed_3Exp", masks["Routed_3Exp"])):
                values = gt_morph if system == "GT" else compute_morphology(mask, fov, device)
                row = {"seed": seed, "system": system, "filename": filename, **meta, **values}
                for m in MORPH:
                    ref = gt_morph[m]; val = values[m]
                    row[m + "_MAE_vs_GT"] = 0.0 if system == "GT" else abs(val - ref)
                    row[m + "_rel_err_pct_vs_GT"] = 0.0 if system == "GT" else (100 * abs(val - ref) / abs(ref) if ref else None)
                morph_rows.append(row)
            if si == 0:
                a, b = current["E_full"], current["Routed_3Exp"]
                case_candidates.append({"filename": filename, **meta, "empty_gt": bool(cache["gt_pixels"] == 0),
                    "routed_dice": current["Routed_3Exp"]["dice"], "cldice_gain": None if a["cldice"] is None or b["cldice"] is None else b["cldice"] - a["cldice"],
                    "q33_8n_gain": None if a["q33_8n"] is None or b["q33_8n"] is None else b["q33_8n"] - a["q33_8n"]})
    seed_rows = summarize_seed(metric_rows)
    write_csv(args.out_dir / "per_image_metrics.csv", metric_rows); write_csv(args.out_dir / "summary_by_seed.csv", seed_rows)
    write_csv(args.out_dir / "summary_multiseed.csv", multiseed_summary(seed_rows))
    write_csv(args.out_dir / "subgroup_summary.csv", subgroup_summary(metric_rows))
    write_csv(args.out_dir / "morphology_per_image.csv", morph_rows); write_csv(args.out_dir / "morphology_summary.csv", morphology_summary(morph_rows))
    cases_dir = args.out_dir / "cases"; manifest = []
    for case in select_cases(case_candidates, args.export_cases):
        filename = case["filename"]; fov, gt = load_fov_gt(filename, args.orig_dir, args.gt_dir)
        proc = apply_clahe(read_rgb(args.orig_dir / filename), clahe)
        pf = predict_probability(triples[1][0], proc, norm, device, False); pe = predict_probability(triples[2][0], proc, norm, device, False)
        pg = predict_probability(triples[0][0], proc, norm, device, True)
        full = mask_single(pf, fov); routed = mask_anatomy_routed(pg, pf, pe, fov, args.alpha, args.tau, args.r_conn)
        cache = precompute_gt_cache(gt, device); fs, rs = evaluate_mask(full, cache, device), evaluate_mask(routed, cache, device)
        cases_dir.mkdir(parents=True, exist_ok=True); out = cases_dir / (Path(filename).stem + ".png")
        title = (
            f"{filename} · {case['disease_code']} · IC={case['IC']} Blur={case['Blur']} LC={case['LC']} "
            f"| E_full Dice/clDice/q33_8n={fmt3(fs['dice'])}/{fmt3(fs['cldice'])}/{fmt3(fs['q33_8n'])} "
            f"| Routed={fmt3(rs['dice'])}/{fmt3(rs['cldice'])}/{fmt3(rs['q33_8n'])}"
        )
        save_case_figure(out, proc, gt, full, routed, title)
        manifest.append({**case, "panel": out.name, "E_full_dice": fs["dice"], "E_full_cldice": fs["cldice"], "E_full_q33_8n": fs["q33_8n"],
                         "Routed_dice": rs["dice"], "Routed_cldice": rs["cldice"], "Routed_q33_8n": rs["q33_8n"]})
    if args.export_cases: write_csv(cases_dir / "cases_manifest.csv", manifest)


if __name__ == "__main__":
    main()
