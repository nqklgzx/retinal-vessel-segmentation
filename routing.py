from __future__ import annotations

import cv2
import numpy as np


def mask_single(prob: np.ndarray, fov: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    return (prob >= thresh) & fov


def mask_or(
    p1: np.ndarray, p2: np.ndarray, fov: np.ndarray,
    t1: float = 0.5, t2: float = 0.5,
) -> np.ndarray:
    return ((p1 >= t1) | (p2 >= t2)) & fov


def mask_avg(probs: list[np.ndarray], fov: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    return (np.mean(np.stack(probs, axis=0), axis=0) >= thresh) & fov


def mask_anatomy_routed(
    p_global: np.ndarray, p_full: np.ndarray, p_thin: np.ndarray, fov: np.ndarray,
    alpha: float = 0.2, tau_thin: float | None = 0.5, r_conn: int | None = 3,
) -> np.ndarray:
    p_base = (1.0 - alpha) * p_full + alpha * p_global
    base = (p_base >= 0.5) & fov
    if tau_thin is None:
        return base
    cand = (p_thin >= tau_thin) & fov
    if r_conn is None:
        return base | cand
    if not base.any() or not cand.any():
        return base
    if r_conn == 0:
        dilated_base = base
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_conn + 1, 2 * r_conn + 1))
        dilated_base = cv2.dilate(base.astype(np.uint8), kernel) > 0
    num_labels, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    touched = np.unique(labels[dilated_base & (labels > 0)])
    keep = np.zeros(num_labels, dtype=bool)
    keep[touched] = True
    return (base | keep[labels]) & fov
