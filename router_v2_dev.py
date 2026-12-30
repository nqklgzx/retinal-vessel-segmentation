from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch

# Optional OOF probability directories (override via environment variables if running --split oof470)
from metrics import evaluate_mask, load_prob, precompute_gt_cache
from routing import mask_anatomy_routed, mask_single


ROOT = Path(__file__).resolve().parent
OOF_GLOBAL = Path(os.environ.get("OOF_GLOBAL_PROBS", str(ROOT / "runs/oof/global_probabilities")))
OOF_FULL = Path(os.environ.get("OOF_FULL_PROBS", str(ROOT / "runs/oof/full_probabilities")))
OOF_THIN_S43 = Path(os.environ.get("OOF_THIN_PROBS", str(ROOT / "runs/oof/thin_probabilities")))
CACHE = ROOT / "cache"
VAL_GLOBAL = ROOT / "runs/ablation/A3_global_raw_div255_20e1p_s43/probabilities"
VAL_FULL = ROOT / "runs/ablation/A3_full_raw_div255_20e2p_s43/probabilities"
VAL_SKEL = ROOT / "runs/ablation/A4_skel_raw_div255_20e2p_s43/probabilities"
METRIC_FIELDS = ("dice", "cldice", "sensitivity", "precision", "iou", "q33_8n")
RISK_NAMES = ("risk_img_blur", "risk_img_contrast", "risk_single_entropy",
              "risk_cross_disagree", "risk_triage_combo")
SYSTEM_NAMES = ("E_global", "E_full", "Static_a0.25_r1", "Adapt_agree_015_045",
                "Adapt_agree_015_055", "Adapt_agree_020_050", "Pixel_conf_a0.25",
                "Hysteresis_040_060_r1", "Static_hyst_040_060_r1")


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def probability_paths(row: dict, split: str) -> tuple[Path, Path, Path]:
    fn = row["filename"]
    if split == "val120":
        return (VAL_GLOBAL / f"{fn}.npz", VAL_FULL / f"{fn}.npz", VAL_SKEL / f"{fn}.npz")
    fold_dir = f"fold_{row['fold']}"
    return (OOF_GLOBAL / f"{fn}.npz",
            OOF_FULL / fold_dir / f"{fn}.npz", OOF_THIN_S43 / fold_dir / f"{fn}.npz")


def load_cached_image(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stem = Path(row["filename"]).stem
    fov = np.load(CACHE / "fov" / f"{stem}.npy").astype(bool)
    gt = (np.load(CACHE / "gt" / f"{stem}.npy") > 0) & fov
    raw_rgb = np.load(CACHE / "raw" / f"{stem}.npy")
    if raw_rgb.shape != fov.shape + (3,):
        raise ValueError(f"Unexpected cached raw image shape for {row['filename']}: {raw_rgb.shape}")
    return fov, gt, raw_rgb


def cross_scale_agreement(p_global: np.ndarray, p_full: np.ndarray, fov: np.ndarray) -> float:
    g_bin, f_bin = (p_global >= 0.5) & fov, (p_full >= 0.5) & fov
    denom = int(g_bin.sum() + f_bin.sum())
    return 1.0 if denom == 0 else float(2 * (g_bin & f_bin).sum() / denom)


def connected_gate(base: np.ndarray, cand: np.ndarray, fov: np.ndarray,
                   high: np.ndarray | None = None) -> np.ndarray:
    if not base.any() or not cand.any():
        return base.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(base.astype(np.uint8), kernel) > 0
    count, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    touched = np.unique(labels[dilated & (labels > 0)])
    if high is not None:
        touched = np.intersect1d(touched, np.unique(labels[high & (labels > 0)]),
                                 assume_unique=True)
    keep = np.zeros(count, dtype=bool)
    keep[touched] = True
    return (base | keep[labels]) & fov


def build_masks(p_global: np.ndarray, p_full: np.ndarray, p_e3: np.ndarray,
                fov: np.ndarray, agree_gf: float) -> dict[str, np.ndarray]:
    t = float(np.clip((0.88 - agree_gf) / (0.88 - 0.72), 0.0, 1.0))
    a45, a55, a20_50 = 0.15 + 0.30 * t, 0.15 + 0.40 * t, 0.20 + 0.30 * t
    route = lambda alpha: mask_anatomy_routed(
        p_global, p_full, p_e3, fov, alpha=alpha, tau_thin=0.50, r_conn=1)
    static, adapt45, adapt55, adapt20_50 = route(0.25), route(a45), route(a55), route(a20_50)
    cf, cg = np.abs(2.0 * p_full - 1.0) + 0.05, np.abs(2.0 * p_global - 1.0) + 0.05
    pixel_base = ((0.75 * cf * p_full + 0.25 * cg * p_global) /
                  (0.75 * cf + 0.25 * cg) >= 0.5) & fov
    pixel = connected_gate(pixel_base, (p_e3 >= 0.50) & fov, fov)
    adapt_base = mask_anatomy_routed(p_global, p_full, p_e3, fov, alpha=a55, tau_thin=None)
    static_base = mask_anatomy_routed(p_global, p_full, p_e3, fov, alpha=0.25, tau_thin=None)
    low, high = (p_e3 >= 0.40) & fov, (p_e3 >= 0.60) & fov
    return {
        "E_global": mask_single(p_global, fov, 0.5), "E_full": mask_single(p_full, fov, 0.5),
        "Static_a0.25_r1": static, "Adapt_agree_015_045": adapt45,
        "Adapt_agree_015_055": adapt55, "Adapt_agree_020_050": adapt20_50,
        "Pixel_conf_a0.25": pixel,
        "Hysteresis_040_060_r1": connected_gate(adapt_base, low, fov, high),
        "Static_hyst_040_060_r1": connected_gate(static_base, low, fov, high),
    }


def risk_scores(raw_rgb: np.ndarray, p_full: np.ndarray, fov: np.ndarray,
                agree_gf: float, mask_static: np.ndarray) -> dict[str, float]:
    green = raw_rgb[:, :, 1]
    eroded = cv2.erode(fov.astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    if not eroded.any():
        eroded = fov
    lap = cv2.Laplacian(green, cv2.CV_64F)
    density = float(mask_static.sum()) / max(int(fov.sum()), 1)
    disagree = 1.0 - agree_gf
    return {
        "risk_img_blur": -float(lap[eroded].var()),
        "risk_img_contrast": -float(green[fov].std()),
        "risk_single_entropy": float(np.mean(4.0 * p_full[fov] * (1.0 - p_full[fov])))
                               / max(float(np.mean(p_full[fov])), 1e-4),
        "risk_cross_disagree": disagree,
        "risk_triage_combo": 0.7 * disagree + 0.3 * float(np.clip((0.05 - density) / 0.05, 0, 1)),
    }


def average_ranks(values: np.ndarray) -> np.ndarray:
    order, ranks = np.argsort(values, kind="mergesort"), np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), len(labels) - int(labels.sum())
    if not n_pos or not n_neg:
        return None
    ranks = average_ranks(np.asarray(scores, dtype=np.float64))
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2:
        return None
    x, y = average_ranks(left), average_ranks(right)
    x, y = x - x.mean(), y - y.mean()
    denom = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    return None if denom == 0 else float(np.dot(x, y) / denom)


def aggregate(rows: list[dict]) -> dict:
    nonempty = [row for row in rows if not row["empty_gt"]]
    result = {
        key: (float(np.mean([r[key] for r in nonempty if r[key] is not None]))
              if any(r[key] is not None for r in nonempty) else None)
        for key in METRIC_FIELDS
    }
    result.update(n_images=len(rows), n_nonempty_gt=len(nonempty),
                  total_fp=sum(r["fp"] for r in rows),
                  empty_gt_fp=sum(r["fp"] for r in rows if r["empty_gt"]))
    return result


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val120", "oof470"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    manifest = ROOT / "splits" / ("val_120.csv" if args.split == "val120" else "train_470_oof.csv")
    rows = read_manifest(manifest)
    if args.limit:
        rows = rows[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    systems, triage = {name: [] for name in SYSTEM_NAMES}, []

    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            fov, gt, raw_rgb = load_cached_image(row)
            gt_cache = precompute_gt_cache(gt, device)
            gp, fp, e3p = probability_paths(row, args.split)
            p_global, p_full, p_e3 = load_prob(gp, fov), load_prob(fp, fov), load_prob(e3p, fov)
            agree = cross_scale_agreement(p_global, p_full, fov)
            masks = build_masks(p_global, p_full, p_e3, fov, agree)
            scored = {name: evaluate_mask(mask, gt_cache, device) for name, mask in masks.items()}
            meta = {key: row[key] for key in ("filename", "disease_code", "IC", "Blur", "LC")}
            if args.split == "oof470":
                meta["fold"] = row["fold"]
            for name in SYSTEM_NAMES:
                systems[name].append({**meta, **scored[name]})
            static = scored["Static_a0.25_r1"]
            triage.append({
                **meta, "empty_gt": static["empty_gt"], "true_dice": static["dice"],
                "true_cldice": static["cldice"], "true_sensitivity": static["sensitivity"],
                "true_precision": static["precision"], "true_iou": static["iou"],
                "true_q33_8n": static["q33_8n"], "total_fp": static["fp"],
                "fail_dice_lt_085": int(not static["empty_gt"] and static["dice"] < 0.85),
                "fail_dice_lt_080": int(not static["empty_gt"] and static["dice"] < 0.80),
                "degraded_quality": int(any(str(row[k]) == "0" for k in ("IC", "Blur", "LC"))),
                **risk_scores(raw_rgb, p_full, fov, agree, masks["Static_a0.25_r1"]),
            })
            if index % 20 == 0 or index == len(rows):
                print(f"[{args.split}] processed {index}/{len(rows)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_fields = ["system", "n_images", "n_nonempty_gt", *METRIC_FIELDS,
                      "total_fp", "empty_gt_fp"]
    summary = [{"system": name, **aggregate(systems[name])} for name in SYSTEM_NAMES]
    write_csv(args.out_dir / "routing_v2_summary.csv", summary, summary_fields)

    groups = [("disease_code", v) for v in ("A", "D", "G", "N")]
    groups += [(k, v) for k, values in (("IC", ("0",)), ("Blur", ("0", "1")),
                                        ("LC", ("0", "1"))) for v in values]
    subgroup = []
    for kind, value in groups:
        for system in SYSTEM_NAMES:
            selected = [r for r in systems[system] if str(r[kind]) == value]
            subgroup.append({"group_type": kind, "group_value": value, "system": system,
                             **aggregate(selected)})
    write_csv(args.out_dir / "routing_v2_subgroups.csv", subgroup,
              ["group_type", "group_value", *summary_fields])

    nonempty = [r for r in triage if not r["empty_gt"]]
    for risk in RISK_NAMES:
        for rank, row in enumerate(sorted(triage, key=lambda r: (-r[risk], r["filename"])), 1):
            row[f"{risk}_rank"] = rank
    per_fields = ["filename", "disease_code", "IC", "Blur", "LC"]
    if args.split == "oof470":
        per_fields.append("fold")
    per_fields += ["empty_gt", "true_dice", "true_cldice", "true_sensitivity", "true_precision",
                   "true_iou", "true_q33_8n", "total_fp", "fail_dice_lt_085", "fail_dice_lt_080",
                   "degraded_quality"]
    for risk in RISK_NAMES:
        per_fields += [risk, f"{risk}_rank"]
    write_csv(args.out_dir / "triage_per_image.csv", triage, per_fields)

    targets = {
        "dice_lt_085": np.asarray([r["fail_dice_lt_085"] for r in nonempty]),
        "dice_lt_080": np.asarray([r["fail_dice_lt_080"] for r in nonempty]),
        "degraded_quality": np.asarray([r["degraded_quality"] for r in nonempty]),
    }
    loss = np.asarray([1.0 - r["true_dice"] for r in nonempty])
    auroc_rows = []
    for risk in RISK_NAMES:
        scores = np.asarray([r[risk] for r in nonempty], dtype=np.float64)
        out = {"risk_score": risk, "n_nonempty_gt": len(nonempty),
               "spearman_rho_1_minus_dice": spearman(scores, loss)}
        for target, labels in targets.items():
            out[f"n_positive_{target}"], out[f"auroc_{target}"] = int(labels.sum()), auroc(labels, scores)
        auroc_rows.append(out)
    auroc_fields = ["risk_score", "n_nonempty_gt", "spearman_rho_1_minus_dice"]
    for target in targets:
        auroc_fields += [f"n_positive_{target}", f"auroc_{target}"]
    write_csv(args.out_dir / "triage_auroc_summary.csv", auroc_rows, auroc_fields)

    all_dice = float(np.mean([r["true_dice"] for r in nonempty])) if nonempty else None
    curve = []
    for rate in (0.00, 0.05, 0.10, 0.15, 0.20):
        k = int(round(len(nonempty) * rate))
        ranked = sorted(nonempty, key=lambda r: (-r["risk_triage_combo"], r["filename"]))
        referred, accepted = ranked[:k], ranked[k:]
        mean_dice = float(np.mean([r["true_dice"] for r in accepted])) if accepted else None
        mean_cldice = float(np.mean([r["true_cldice"] for r in accepted])) if accepted else None
        curve.append({
            "referral_rate": f"{rate:.2f}", "k_referred": k, "n_auto_accepted": len(accepted),
            "mean_dice": mean_dice, "mean_cldice": mean_cldice,
            "dice_gain_vs_all": None if mean_dice is None or all_dice is None else mean_dice - all_dice,
            "failures_lt080_caught": sum(r["fail_dice_lt_080"] for r in referred),
            "failures_lt080_total": sum(r["fail_dice_lt_080"] for r in nonempty),
        })
    write_csv(args.out_dir / "triage_selective_curve.csv", curve, [
        "referral_rate", "k_referred", "n_auto_accepted", "mean_dice", "mean_cldice",
        "dice_gain_vs_all", "failures_lt080_caught", "failures_lt080_total"])
    print(f"Wrote routing v2 and triage summaries for {len(rows)} images to {args.out_dir}")


if __name__ == "__main__":
    main()

