from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from eval_routing_suite import load_models, predict_probability, read_metadata, read_rgb, write_csv
from metrics import evaluate_mask, load_fov_gt, precompute_gt_cache
from routing import mask_anatomy_routed
from router_v2_dev import RISK_NAMES, auroc, cross_scale_agreement, risk_scores, spearman
from eval_chasedb1 import DEFAULT_CHASE, read_mask
from paths import resolve_fives_dir

FIVES = resolve_fives_dir()
DATA = {
    "val120": (Path("splits/val_120.csv"), FIVES / "train/Original", FIVES / "train/Ground truth"),
    "official_test200": (Path("splits/test_200_meta.csv"), FIVES / "test/Original", FIVES / "test/Ground truth"),
}
RATES = (0.00, 0.05, 0.10, 0.15, 0.20)


def mean(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None


def std(xs):
    xs = [float(x) for x in xs if x is not None and np.isfinite(float(x))]
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0 if xs else None


def metric_rows(rows, chase):
    result = []
    thresholds = (0.85, 0.80, 0.78) if chase else (0.85, 0.80)
    for seed in sorted({r["seed"] for r in rows}):
        for risk in RISK_NAMES:
            sub = [r for r in rows if r["seed"] == seed and not r["empty_gt"]]
            labels = {t: np.array([r["true_dice"] < t for r in sub]) for t in thresholds}
            scores = np.array([r[risk] for r in sub])
            row = {"seed": seed, "risk_score": risk, "n_nonempty": len(sub),
                   "mean_routed_dice": mean([r["true_dice"] for r in sub]),
                   "spearman_rho_1_minus_dice": spearman(scores, 1 - np.array([r["true_dice"] for r in sub]))}
            for t, label in labels.items():
                key = f"{int(t * 100):03d}"
                row[f"n_lt_{key}"] = int(label.sum())
                row[f"auroc_dice_lt_{key}"] = auroc(label, scores)
            degraded = np.array([r["degraded_quality"] for r in sub], dtype=bool)
            row["n_degraded"] = int(degraded.sum())
            row["auroc_degraded_quality"] = auroc(degraded, scores)
            result.append(row)
    return result


def selective(rows):
    out = []
    for seed in sorted({r["seed"] for r in rows}):
        sub = [r for r in rows if r["seed"] == seed and not r["empty_gt"]]
        for risk in RISK_NAMES:
            ranked = sorted(sub, key=lambda r: (-r[risk], r["filename"]))
            all_dice = mean([r["true_dice"] for r in sub])
            for rate in RATES:
                k = int(round(rate * len(sub)))
                referred, accepted = ranked[:k], ranked[k:]
                row = {"seed": seed, "risk_score": risk, "referral_rate": f"{rate:.2f}",
                       "n_auto_accepted": len(accepted),
                       "mean_dice": mean([r["true_dice"] for r in accepted]),
                       "mean_cldice": mean([r["true_cldice"] for r in accepted]),
                       "dice_gain_vs_all": None if not accepted else mean([r["true_dice"] for r in accepted]) - all_dice}
                for t in (0.80, 0.85):
                    key = f"{int(t * 100):03d}"
                    row[f"failures_lt{key}_caught"] = sum(r["true_dice"] < t for r in referred)
                    row[f"failures_lt{key}_total"] = sum(r["true_dice"] < t for r in sub)
                out.append(row)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("val120", "official_test200", "chasedb1"), required=True)
    p.add_argument("--config", type=Path, default=Path("frozen_config.json"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--confirm-frozen", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save-probs", default="")
    a = p.parse_args()
    if a.dataset == "official_test200" and not a.confirm_frozen: p.error("official_test200 requires --confirm-frozen")
    if a.limit < 0: p.error("--limit must be nonnegative")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    seeds, alpha, tau = cfg["training"]["seeds"], cfg["routing"]["alpha"], cfg["routing"]["tau"]
    r_conn, norm = cfg["routing"]["r_conn"], cfg["preprocessing"]["norm"]
    ck = cfg["checkpoints"]
    paths = [[Path(x) for x in ck[key]] for key in ("global512", "full2048", "skel2048")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_models(group, expert, device)[0] for group, expert in zip(paths, ("global512", "full2048", "expert3"))]
    chase = a.dataset == "chasedb1"
    if chase:
        files = sorted(DEFAULT_CHASE.glob("Image_*.jpg"))
        if len(files) != 28: p.error(f"expected 28 CHASE images, found {len(files)}")
        if a.limit: files = files[:a.limit]
    else:
        meta_path, orig_dir, gt_dir = DATA[a.dataset]
        metadata = read_metadata(meta_path)
        files = list(metadata)[:a.limit or None]
    save_names = set(a.save_probs.split(",")) - {""}
    rows = []
    for item in files:
        filename = item.name if chase else item
        if chase:
            rgb = read_rgb(item); h, w = rgb.shape[:2]
            gt = read_mask(DEFAULT_CHASE / f"{item.stem}_1stHO.png")
            fov = rgb.max(axis=2) > 5
        else:
            fov, gt = load_fov_gt(filename, orig_dir, gt_dir); rgb = read_rgb(orig_dir / filename)
        cache = precompute_gt_cache(gt, device)
        meta = {"disease_code": "CHASE", "IC": 1, "Blur": 1, "LC": 1} if chase else metadata[filename]
        for si, seed in enumerate(seeds):
            work = cv2.resize(rgb, (rgb.shape[1] * 2, rgb.shape[0] * 2), interpolation=cv2.INTER_CUBIC) if chase else rgb
            wfov = work.max(axis=2) > 5 if chase else fov
            probs = [predict_probability(models[j][si], work, norm, device, j == 0) for j in range(3)]
            probs = [np.where(wfov, q, 0).astype(np.float32) for q in probs]
            if chase:
                probs = [cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR) for q in probs]
                for q in probs: q[~fov] = 0
            pg, pf, pe = probs
            mask = mask_anatomy_routed(pg, pf, pe, fov, alpha, tau, r_conn)
            agree = cross_scale_agreement(pg, pf, fov)
            res = evaluate_mask(mask, cache, device)
            row = {"seed": seed, "filename": filename, **meta, "empty_gt": res["empty_gt"],
                   "true_dice": res["dice"], "true_cldice": res["cldice"], "agree_gf": agree,
                   "vessel_density": float(mask.sum()) / max(int(fov.sum()), 1),
                   "degraded_quality": int(any(str(meta[k]) == "0" for k in ("IC", "Blur", "LC"))),
                   **risk_scores(rgb, pf, fov, agree, mask)}
            rows.append(row)
            if si == 1 and filename in save_names:
                dest = a.out_dir / "probs" / f"{Path(filename).stem}.npz"; dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest, p_global=pg.astype(np.float16), p_full=pf.astype(np.float16), p_skel=pe.astype(np.float16))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(a.out_dir / "triage_per_image_by_seed.csv", rows)
    avg = []
    for filename in dict.fromkeys(r["filename"] for r in rows):
        group = [r for r in rows if r["filename"] == filename]
        row = {k: group[0][k] for k in ("filename", "disease_code", "IC", "Blur", "LC", "empty_gt", "degraded_quality")}
        for k in ("true_dice", "true_cldice", "agree_gf", "vessel_density", *RISK_NAMES): row[k] = mean([r[k] for r in group])
        avg.append(row)
    avg.sort(key=lambda r: (-r["risk_triage_combo"], r["filename"]))
    for i, r in enumerate(avg, 1): r["rank_triage_combo"] = i
    for i, r in enumerate(sorted(avg, key=lambda r: (-r["risk_cross_disagree"], r["filename"])), 1): r["rank_cross_disagree"] = i
    write_csv(a.out_dir / "triage_per_image_mean.csv", avg)
    byseed = metric_rows(rows, chase); write_csv(a.out_dir / "triage_by_seed.csv", byseed)
    summary = []
    for risk in RISK_NAMES:
        group = [r for r in byseed if r["risk_score"] == risk]
        row = {"risk_score": risk}
        for k in byseed[0]:
            if k not in ("seed", "risk_score"): row[k + "_mean"], row[k + "_std"] = mean([r[k] for r in group]), std([r[k] for r in group])
        nonempty = [r for r in avg if not r["empty_gt"]]; labels85 = np.array([r["true_dice"] < .85 for r in nonempty]); labels80 = np.array([r["true_dice"] < .80 for r in nonempty]); scores = np.array([r[risk] for r in nonempty])
        row.update(ensemble_auroc_dice_lt_085=auroc(labels85, scores), ensemble_auroc_dice_lt_080=auroc(labels80, scores), ensemble_spearman_rho=spearman(scores, 1 - np.array([r["true_dice"] for r in nonempty])))
        summary.append(row)
    write_csv(a.out_dir / "triage_multiseed_summary.csv", summary)
    sel = selective(rows); grouped = []
    for risk in RISK_NAMES:
        for rate in (f"{x:.2f}" for x in RATES):
            group = [r for r in sel if r["risk_score"] == risk and r["referral_rate"] == rate]
            row = {"risk_score": risk, "referral_rate": rate}
            for k in group[0]:
                if k not in ("seed", "risk_score", "referral_rate"): row[k + "_mean"], row[k + "_std"] = mean([r[k] for r in group]), std([r[k] for r in group])
            grouped.append(row)
    write_csv(a.out_dir / "triage_selective_multiseed.csv", grouped)


if __name__ == "__main__": main()
