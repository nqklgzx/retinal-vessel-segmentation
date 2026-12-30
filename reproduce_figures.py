"""Reproduce key quantitative figures directly from archived CSV results (no raw dataset required)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_subgroups(res_dir: Path, out_dir: Path) -> Path:
    df = pd.read_csv(res_dir / "official_test200_final" / "subgroup_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

    # Panel A: Disease subgroups (Dice & clDice for E_full vs Routed_3Exp)
    dis = df[df["subgroup"] == "disease_code"]
    codes = ["N", "A", "D", "G"]
    labels = ["Normal (N)", "AMD (A)", "DR (D)", "Glaucoma (G)"]
    x = np.arange(len(codes))
    w = 0.28
    ef_cl = [dis[(dis["value"] == c) & (dis["system"] == "E_full")]["cldice_mean"].iloc[0] for c in codes]
    rt_cl = [dis[(dis["value"] == c) & (dis["system"] == "Routed_3Exp")]["cldice_mean"].iloc[0] for c in codes]
    axes[0].bar(x - w / 2, ef_cl, w, label="E_full (HD Single)", color="#6c8ebf")
    axes[0].bar(x + w / 2, rt_cl, w, label="Routed_3Exp (Ours)", color="#d65f5f")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0.82, 0.96)
    axes[0].set_ylabel("clDice (3-seed mean)")
    axes[0].set_title("FIVES Test200: Disease Subgroups (clDice)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False)

    # Panel B: Low-contrast (LC=0) vs Clear (LC=1) clDice gain
    lc = df[df["subgroup"] == "LC"]
    lc_vals = ["0", "1"]
    lc_labels = ["Low Contrast (LC=0, n=16)", "Clear (LC=1, n=184)"]
    gains = []
    for v in lc_vals:
        ef = lc[(lc["value"].astype(str) == v) & (lc["system"] == "E_full")]["cldice_mean"].iloc[0]
        rt = lc[(lc["value"].astype(str) == v) & (lc["system"] == "Routed_3Exp")]["cldice_mean"].iloc[0]
        gains.append((rt - ef) * 100.0)
    bars = axes[1].bar(lc_labels, gains, width=0.45, color=["#e07a5f", "#81b29a"])
    for b, g in zip(bars, gains):
        axes[1].text(b.get_x() + b.get_width() / 2, g + 0.04, f"+{g:.2f} pp", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylabel("clDice Gain vs E_full (pp)")
    axes[1].set_title("FIVES Test200: Image Contrast Stratification")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "fig_repro_01_subgroups.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_zero_gt_triage(res_dir: Path, out_dir: Path) -> Path:
    df = pd.read_csv(res_dir / "triage_official_test200_3seed" / "triage_selective_multiseed.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    styles = [
        ("risk_triage_combo", "Cross-Scale Triage Combo (Ours)", "#d62728", "-o"),
        ("risk_cross_disagree", "Cross-Scale Disagreement Only", "#ff7f0e", "--s"),
        ("risk_single_entropy", "Single-Model Entropy", "#1f77b4", "-.^"),
        ("risk_img_blur", "Image Blur Baseline", "#7f7f7f", ":d"),
    ]
    for key, label, color, fmt in styles:
        sub = df[df["risk_score"] == key].sort_values("referral_rate")
        if sub.empty:
            continue
        ax.plot(sub["referral_rate"] * 100, sub["mean_dice_mean"], fmt, label=label, color=color, linewidth=2, markersize=5)
    ax.set_xlabel("Referral Rate to Human Review (%)")
    ax.set_ylabel("Auto-Accepted Group Mean Dice")
    ax.set_title("FIVES Test200: Zero-GT Selective Referral Curve (3-seed mean)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = out_dir / "fig_repro_02_zero_gt_triage.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_morphology_error(res_dir: Path, out_dir: Path) -> Path:
    df = pd.read_csv(res_dir / "official_test200_final" / "morphology_summary.csv")
    sub = df[df["group"] == "overall"]
    metrics = [
        ("connected_components", "Fragmentation\n(Components)"),
        ("area_density_pct", "Vessel Area\nDensity"),
        ("median_diameter_px", "Median\nDiameter"),
        ("bifurcation_count", "Bifurcation\nCount"),
    ]
    ef_err, rt_err, labels = [], [], []
    for m, lbl in metrics:
        ef = sub[(sub["system"] == "E_full") & (sub["metric"] == m)]["MAE_vs_GT"].iloc[0]
        rt = sub[(sub["system"] == "Routed_3Exp") & (sub["metric"] == m)]["MAE_vs_GT"].iloc[0]
        # Relative reduction (%) vs E_full MAE
        ef_err.append(100.0)
        rt_err.append(rt / ef * 100.0 if ef > 0 else 100.0)
        labels.append(lbl)

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    ax.bar(x - w / 2, ef_err, w, label="E_full MAE (Normalized = 100%)", color="#6c8ebf")
    bars = ax.bar(x + w / 2, rt_err, w, label="Routed_3Exp MAE (% of E_full)", color="#d65f5f")
    for b, val in zip(bars, rt_err):
        delta = val - 100.0
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{delta:+.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.axhline(100.0, color="#444", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Relative MAE vs E_full (%)")
    ax.set_title("FIVES Test200: Downstream Vascular Morphology Error Reduction")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    out_path = out_dir / "fig_repro_03_morphology_error.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_chasedb1(res_dir: Path, out_dir: Path) -> Path:
    df = pd.read_csv(res_dir / "chasedb1_external_final" / "chasedb1_summary.csv")
    sub = df[df["gt_observer"] == "1stHO"]
    entries = [
        ("human", "Human_1st_vs_2nd", "Human Inter-Rater\n(2ndHO vs 1stHO)"),
        ("native", "Routed_3Exp", "Routed_3Exp\n(Native 1x)"),
        ("fov_matched", "E_full", "E_full\n(2x FOV-Matched)"),
        ("fov_matched", "Routed_3Exp", "Routed_3Exp\n(2x FOV-Matched)"),
    ]
    dice_vals, cldice_vals, labels = [], [], []
    for mode, sys_name, lbl in entries:
        row = sub[(sub["mode"] == mode) & (sub["system"] == sys_name)]
        if row.empty:
            continue
        dice_vals.append(row["dice_mean"].iloc[0])
        cldice_vals.append(row["cldice_mean"].iloc[0])
        labels.append(lbl)

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    b1 = ax.bar(x - w / 2, dice_vals, w, label="Dice", color="#4c78a8")
    b2 = ax.bar(x + w / 2, cldice_vals, w, label="clDice", color="#f58518")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.70, 0.88)
    ax.set_ylabel("Score vs 1stHO (28 eyes)")
    ax.set_title("CHASE_DB1 Zero-Shot External Validation & 2x FOV Alignment")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path = out_dir / "fig_repro_04_chasedb1_external.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce key report figures from archived CSV tables.")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--out-dir", type=Path, default=ROOT / "reproduce_out" / "figures")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        plot_subgroups(args.results_dir, args.out_dir),
        plot_zero_gt_triage(args.results_dir, args.out_dir),
        plot_morphology_error(args.results_dir, args.out_dir),
        plot_chasedb1(args.results_dir, args.out_dir),
    ]
    for path in outputs:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
