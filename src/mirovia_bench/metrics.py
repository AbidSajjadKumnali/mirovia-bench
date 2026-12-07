"""Image-quality metrics, following fastMRI's evaluation conventions.

fastMRI computes PSNR and SSIM with the data range set to the maximum of the
ground-truth *volume* (stored as the h5 attribute ``max``), not the slice.
We do the same so numbers are comparable with published fastMRI results.
"""
from __future__ import annotations

import numpy as np


def nmse(gt: np.ndarray, pred: np.ndarray) -> float:
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    return float(np.linalg.norm(gt - pred) ** 2 / np.linalg.norm(gt) ** 2)


def psnr(gt: np.ndarray, pred: np.ndarray, maxval: float) -> float:
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    mse = np.mean((gt - pred) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(maxval ** 2 / mse))


def ssim(gt: np.ndarray, pred: np.ndarray, maxval: float) -> float:
    """2-D SSIM via scikit-image, as fastMRI does (7x7 window, default constants)."""
    from skimage.metrics import structural_similarity

    return float(structural_similarity(np.asarray(gt, dtype=np.float64),
                                       np.asarray(pred, dtype=np.float64),
                                       data_range=maxval))


def all_metrics(gt: np.ndarray, pred: np.ndarray, maxval: float) -> dict:
    if gt.shape != pred.shape:
        raise ValueError(f"shape mismatch: gt {gt.shape} vs pred {pred.shape}")
    if not np.all(np.isfinite(pred)):
        raise ValueError("prediction contains NaN or Inf")
    return {"psnr": psnr(gt, pred, maxval), "ssim": ssim(gt, pred, maxval), "nmse": nmse(gt, pred)}
