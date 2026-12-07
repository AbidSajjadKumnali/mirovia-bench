"""Zero-filled reconstruction: inverse FFT of the undersampled k-space (CPU baseline)."""
from __future__ import annotations

import numpy as np

from mirovia_bench.data import SliceData, center_crop, ifft2c
from mirovia_bench.masks import column_mask


class ZeroFilled:
    uses_gpu = False

    def __init__(self, track: str):
        self.track = track

    def load(self, device=None):
        return self

    def prepare(self, sd: SliceData, accel: int, cf: float):
        width = sd.kspace.shape[-1]
        mask, _ = column_mask(width, accel, cf, sd.ref.fname)
        return sd.kspace * mask  # broadcasts over rows (and coils)

    def run(self, prep, steps: int, precision: str, seed: int):
        img = center_crop(ifft2c(prep), 320, 320)
        if self.track == "multicoil":
            recon = np.sqrt((np.abs(img) ** 2).sum(0))
        else:
            recon = np.abs(img)
        return recon.astype(np.float32), 0
