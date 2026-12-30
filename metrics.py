from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


IMAGE_SIZE = (2048, 2048)
SKELETON_ITERATIONS = 50


def _erode(x: torch.Tensor) -> torch.Tensor:
    padded = F.pad(x, (1, 1, 1, 1), value=0)
    return -F.max_pool2d(-padded, kernel_size=3, stride=1)


def _dilate(x: torch.Tensor) -> torch.Tensor:
    padded = F.pad(x, (1, 1, 1, 1), value=0)
    return F.max_pool2d(padded, kernel_size=3, stride=1)


def _skeleton(x: torch.Tensor, max_iterations: int = SKELETON_ITERATIONS) -> torch.Tensor:
    work = x.float()
    skeleton = torch.zeros_like(work)
    for _ in range(max_iterations):
        eroded = _erode(work)
        opened = _dilate(eroded)
        skeleton = torch.maximum(skeleton, (work - opened).clamp_min(0))
        work = eroded
        if not torch.any(work):
            break
    return skeleton > 0


def precompute_gt_cache(
    gt_bool: np.ndarray,
    device: torch.device,
    q33_cutoff: float = 4.123105525970459,
) -> dict:
    gt = np.asarray(gt_bool, dtype=bool)
    gt_t = torch.as_tensor(gt, dtype=torch.bool, device=device)
    gt_skel_t = _skeleton(gt_t.float().reshape(1, 1, *gt.shape))
    gt_skel = gt_skel_t[0, 0].cpu().numpy()
    distance = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    q33_skel_mask = gt_skel & (distance <= q33_cutoff)
    return {
        "gt_t": gt_t,
        "gt_skel_t": gt_skel_t,
        "q33_skel_t": torch.as_tensor(q33_skel_mask, dtype=torch.bool, device=device),
        "gt_pixels": int(gt.sum()),
        "q33_denom": int(q33_skel_mask.sum()),
    }


def evaluate_mask(pred_bool: np.ndarray, gt_cache: dict, device: torch.device) -> dict:
    pred = np.asarray(pred_bool, dtype=bool)
    pred_t = torch.as_tensor(pred, dtype=torch.bool, device=device)
    gt_t = gt_cache["gt_t"]
    if pred_t.shape != gt_t.shape:
        raise ValueError(f"prediction/target shape mismatch: {pred_t.shape} != {gt_t.shape}")

    tp = int((pred_t & gt_t).sum().item())
    fp = int((pred_t & ~gt_t).sum().item())
    fn = int((~pred_t & gt_t).sum().item())
    gt_pixels = gt_cache["gt_pixels"]
    pred_pixels = tp + fp
    empty_gt = gt_pixels == 0
    if empty_gt:
        dice = iou = cldice = 1.0 if fp == 0 else 0.0
        sensitivity = precision = None
        q33_0px = q33_1px = q33_8n = None
    else:
        dice = 2.0 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        sensitivity = tp / gt_pixels
        precision = tp / pred_pixels if pred_pixels else None
        if pred_pixels == 0:
            cldice = 0.0
        else:
            pred_skel_t = _skeleton(pred_t.float().reshape(1, 1, *pred.shape))
            gt_skel_t = gt_cache["gt_skel_t"]
            top_precision = (pred_skel_t & gt_t.reshape(1, 1, *gt_t.shape)).sum().float()
            top_precision /= pred_skel_t.sum().clamp_min(1)
            top_sensitivity = (gt_skel_t & pred_t.reshape(1, 1, *pred_t.shape)).sum().float()
            top_sensitivity /= gt_skel_t.sum().clamp_min(1)
            cl_denom = top_precision + top_sensitivity
            cldice = float((2 * top_precision * top_sensitivity / cl_denom).item()) if cl_denom.item() else 0.0

        qdenom = gt_cache["q33_denom"]
        if qdenom:
            qmask_t = gt_cache["q33_skel_t"]
            q33_0px = float((qmask_t & pred_t).sum().item() / qdenom)
            pred_8n_t = (_dilate(pred_t.float().reshape(1, 1, *pred.shape)) > 0)[0, 0]
            pred_1px_t = pred_t.clone()
            pred_1px_t[1:, :] |= pred_t[:-1, :]
            pred_1px_t[:-1, :] |= pred_t[1:, :]
            pred_1px_t[:, 1:] |= pred_t[:, :-1]
            pred_1px_t[:, :-1] |= pred_t[:, 1:]
            q33_1px = float((qmask_t & pred_1px_t).sum().item() / qdenom)
            q33_8n = float((qmask_t & pred_8n_t).sum().item() / qdenom)
        else:
            q33_0px = q33_1px = q33_8n = None

    return {
        "dice": float(dice), "cldice": float(cldice),
        "sensitivity": None if sensitivity is None else float(sensitivity),
        "precision": None if precision is None else float(precision),
        "iou": float(iou), "fp": fp, "empty_gt": empty_gt,
        "q33_denom": gt_cache["q33_denom"], "q33_0px": q33_0px,
        "q33_1px": q33_1px, "q33_8n": q33_8n,
    }


def load_fov_gt(filename: str, orig_dir: Path, gt_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    orig_path = orig_dir / filename
    gt_path = gt_dir / filename
    if not orig_path.is_file() or not gt_path.is_file():
        raise FileNotFoundError(f"Unable to read image/ground truth for {filename}")
    with Image.open(orig_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    with Image.open(gt_path) as im:
        gt_u8 = np.asarray(im.convert("L"), dtype=np.uint8)
    if rgb.shape[:2] != IMAGE_SIZE or gt_u8.shape != IMAGE_SIZE:
        raise ValueError(f"Unexpected image shape for {filename}: {rgb.shape}, {gt_u8.shape}")
    fov = np.any(rgb != 0, axis=2)
    return fov, (gt_u8 > 0) & fov


def load_prob(path: Path, fov: np.ndarray) -> np.ndarray:
    with np.load(path) as data:
        prob = data["probability"]
    if prob.shape == (512, 512):
        prob = cv2.resize(prob, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    elif prob.shape != IMAGE_SIZE:
        raise ValueError(f"Unexpected probability shape at {path}: {prob.shape}")
    if prob.shape != fov.shape:
        raise ValueError(f"Probability/FOV shape mismatch at {path}: {prob.shape} != {fov.shape}")
    prob = np.asarray(prob, dtype=np.float32)
    if not np.isfinite(prob).all():
        raise ValueError(f"Non-finite probability values at {path}")
    prob[~fov] = 0.0
    return prob
