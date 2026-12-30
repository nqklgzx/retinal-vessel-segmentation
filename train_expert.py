from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from metrics import evaluate_mask, precompute_gt_cache


ROOT = Path(__file__).resolve().parent
IMAGE_SIZE, PATCH, STRIDE = 2048, 512, 256
VARIANT_DIR = {"2.0": "clahe20", "1.5": "clahe15", "none": "raw"}
METRIC_NAMES = ("dice", "cldice", "sensitivity", "precision", "iou",
                "q33_0px", "q33_1px", "q33_8n")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_f = logits.float()
    target_f = target.float()
    probability = torch.sigmoid(logits_f)
    p, t = probability.reshape(-1), target_f.reshape(-1)
    soft_dice = 1.0 - (2.0 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
    bce = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction="mean")
    return bce + soft_dice, bce, soft_dice


def image_tensor(rgb: np.ndarray, norm: str) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255.0)
    if norm == "imagenet":
        mean = x.new_tensor((0.485, 0.456, 0.406))[:, None, None]
        std = x.new_tensor((0.229, 0.224, 0.225))[:, None, None]
        x = (x - mean) / std
    return x


class PatchDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], expert: str, variant: str, norm: str,
                 patches_per_image: int, seed: int, fold: int):
        self.rows, self.expert, self.norm = rows, expert, norm
        self.patch_count = 1 if expert == "global512" else patches_per_image
        self.seed, self.fold, self.epoch = seed, fold, 0
        self.image_dir = ROOT / "cache" / variant
        self.target_dir = ROOT / "cache" / ({"thin2048": "q33", "skel2048": "q33_skel"}.get(expert, "gt"))

    def __len__(self) -> int:
        return len(self.rows) * self.patch_count

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx // self.patch_count]
        stem = Path(row["filename"]).stem
        rgb = np.load(self.image_dir / f"{stem}.npy", mmap_mode="r")
        target = np.load(self.target_dir / f"{stem}.npy", mmap_mode="r")
        if self.expert == "global512":
            rgb = cv2.resize(rgb, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
            target = cv2.resize(target, (PATCH, PATCH), interpolation=cv2.INTER_NEAREST)
        else:
            crop_rng = random.Random(self.seed * 1000003 + (self.fold + 10) * 10007 + self.epoch * 997 + idx * 13)
            top, left = crop_rng.randrange(IMAGE_SIZE - PATCH + 1), crop_rng.randrange(IMAGE_SIZE - PATCH + 1)
            rgb = np.array(rgb[top:top + PATCH, left:left + PATCH], copy=True)
            target = np.array(target[top:top + PATCH, left:left + PATCH], copy=True)
        aug_rng = random.Random(self.seed * 2000003 + (self.fold + 10) * 20011 + self.epoch * 1999 + idx * 29)
        if aug_rng.random() < 0.5:
            rgb, target = np.flip(rgb, axis=1), np.flip(target, axis=1)
        if aug_rng.random() < 0.5:
            rgb, target = np.flip(rgb, axis=0), np.flip(target, axis=0)
        x = image_tensor(rgb, self.norm)
        y = torch.from_numpy(np.ascontiguousarray(target[None])).float()
        return x, y


def model_amp(device: torch.device):
    return torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


def predict(model: torch.nn.Module, filename: str, variant: str, expert: str, norm: str,
            device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    stem = Path(filename).stem
    rgb = np.load(ROOT / "cache" / variant / f"{stem}.npy", mmap_mode="r")
    fov = np.asarray(np.load(ROOT / "cache/fov" / f"{stem}.npy", mmap_mode="r"), dtype=bool)
    model.eval()
    with torch.inference_mode():
        if expert == "global512":
            small = cv2.resize(rgb, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
            x = image_tensor(small, norm).unsqueeze(0).to(device)
            with model_amp(device):
                prob_small = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
            prob = cv2.resize(prob_small, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            prob[~fov] = 0.0
            return prob.astype(np.float32, copy=False), prob_small.astype(np.float32, copy=False)
        positions = [(y, x) for y in range(0, IMAGE_SIZE - PATCH + 1, STRIDE)
                     for x in range(0, IMAGE_SIZE - PATCH + 1, STRIDE)]
        total = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        count = np.zeros_like(total)
        for start in range(0, len(positions), 8):
            batch_pos = positions[start:start + 8]
            batch = np.stack([np.array(rgb[y:y + PATCH, x:x + PATCH], copy=True)
                              for y, x in batch_pos])
            x = torch.stack([image_tensor(im, norm) for im in batch]).to(device)
            with model_amp(device):
                probs = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
            for p, (y, x0) in zip(probs, batch_pos):
                total[y:y + PATCH, x0:x0 + PATCH] += p
                count[y:y + PATCH, x0:x0 + PATCH] += 1.0
        prob = total / np.maximum(count, 1.0)
        prob[~fov] = 0.0
        return prob, prob


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate one FIVES segmentation expert.")
    parser.add_argument("--expert", required=True, choices=("global512", "full2048", "thin2048", "skel2048"))
    parser.add_argument("--clahe", choices=("2.0", "1.5", "none"), default="2.0")
    parser.add_argument("--norm", choices=("div255", "imagenet"), default="div255")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patches-per-image", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--save-probs", action="store_true")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    args = parser.parse_args()
    if args.fold not in (-1, 0, 1, 2, 3, 4):
        parser.error("--fold must be -1 or in 0..4")
    if args.epochs < 1 or args.batch_size < 1 or args.patches_per_image < 1:
        parser.error("epochs, batch-size and patches-per-image must be positive")
    train_rows = read_rows(ROOT / "splits/train_470_oof.csv")
    if args.fold == -1:
        train_rows, val_rows = train_rows, read_rows(ROOT / "splits/val_120.csv")
    else:
        val_rows = [r for r in train_rows if int(r["fold"]) == args.fold]
        train_rows = [r for r in train_rows if int(r["fold"]) != args.fold]
    if args.limit_train > 0:
        train_rows = train_rows[:args.limit_train]
    if args.limit_val > 0:
        val_rows = val_rows[:args.limit_val]
    if not train_rows or not val_rows:
        parser.error("selected train and validation splits must both be nonempty")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variant = VARIANT_DIR[args.clahe]
    patch_count = 1 if args.expert == "global512" else args.patches_per_image
    dataset = PatchDataset(train_rows, args.expert, variant, args.norm, patch_count, args.seed, args.fold)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                        pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(args.seed))
    model = smp.Unet(encoder_name="resnet34", encoder_depth=5, encoder_weights="imagenet",
                     decoder_use_batchnorm=True, decoder_channels=(256, 128, 64, 32, 16),
                     in_channels=3, classes=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("epoch", "lr", "train_loss", "train_bce", "train_soft_dice", "seconds"))
        writer.writeheader()
        train_started = time.perf_counter()
        for epoch in range(args.epochs):
            dataset.epoch = epoch
            model.train()
            epoch_started = time.perf_counter()
            epoch_lr = optimizer.param_groups[0]["lr"]
            sums = np.zeros(3, dtype=np.float64)
            seen = 0
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with model_amp(device):
                    logits = model(x)
                loss, bce, soft_dice = dice_bce_loss(logits.float(), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                n = int(x.shape[0])
                sums += np.array((loss.item(), bce.item(), soft_dice.item())) * n
                seen += n
            scheduler.step()
            writer.writerow({"epoch": epoch + 1, "lr": epoch_lr,
                             "train_loss": sums[0] / seen, "train_bce": sums[1] / seen,
                             "train_soft_dice": sums[2] / seen,
                             "seconds": time.perf_counter() - epoch_started})
            f.flush()
            print(f"epoch {epoch + 1}/{args.epochs}: loss={sums[0] / seen:.6f}", flush=True)
        elapsed_train = time.perf_counter() - train_started

    eval_started = time.perf_counter()
    metrics_rows = []
    prob_dir = args.out_dir / "probabilities"
    if args.save_probs:
        prob_dir.mkdir(parents=True, exist_ok=True)
    for row in val_rows:
        filename, stem = row["filename"], Path(row["filename"]).stem
        prob, stored_prob = predict(model, filename, variant, args.expert, args.norm, device)
        if args.save_probs:
            np.savez(prob_dir / f"{filename}.npz", probability=stored_prob.astype(np.float32))
        gt = np.asarray(np.load(ROOT / "cache/gt" / f"{stem}.npy", mmap_mode="r"), dtype=bool)
        gt_cache = precompute_gt_cache(gt, device)
        result = evaluate_mask(prob >= 0.5, gt_cache, device)
        metrics_rows.append({"filename": filename, **result})
    elapsed_eval = time.perf_counter() - eval_started
    per_image_fields = ("filename", "dice", "cldice", "sensitivity", "precision", "iou", "fp",
                        "empty_gt", "q33_denom", "q33_0px", "q33_1px", "q33_8n")
    with (args.out_dir / "val_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=per_image_fields)
        writer.writeheader()
        writer.writerows(metrics_rows)
    nonempty = [r for r in metrics_rows if not r["empty_gt"]]
    summary = {name: (float(np.mean([r[name] for r in nonempty if r[name] is not None]))
                      if any(r[name] is not None for r in nonempty) else None) for name in METRIC_NAMES}
    summary.update(total_fp=sum(r["fp"] for r in metrics_rows),
                   empty_gt_fp=sum(r["fp"] for r in metrics_rows if r["empty_gt"]))
    (args.out_dir / "val_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(variant_dir=variant, elapsed_train_seconds=elapsed_train, elapsed_eval_seconds=elapsed_eval,
                  train_images=len(train_rows), val_images=len(val_rows))
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "config": config}, args.out_dir / "last_model.pt")
    print(f"Evaluation complete in {elapsed_eval:.1f}s; results: {args.out_dir}")


if __name__ == "__main__":
    main()
