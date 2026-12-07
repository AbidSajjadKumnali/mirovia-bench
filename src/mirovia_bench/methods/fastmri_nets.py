"""Pretrained fastMRI networks (MIT licence, facebookresearch/fastMRI).

* U-Net, knee single-coil leaderboard weights.
* E2E-VarNet, knee multi-coil leaderboard weights.

Architectures and weight files follow fastmri_examples/*/run_pretrained_*_inference.py.
Preprocessing follows fastMRI's UnetDataTransform / VarNetDataTransform, but the
mask is applied here so every method uses the same mask family and seed.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np

from mirovia_bench.data import SliceData
from mirovia_bench.masks import column_mask

WEIGHTS_DIR = Path(os.environ.get("MIROVIA_WEIGHTS", "weights"))
UNET_SC_WEIGHTS = "knee_sc_leaderboard_state_dict.pt"
VARNET_MC_WEIGHTS = "knee_leaderboard_state_dict.pt"


def autocast_ctx(precision: str):
    import torch

    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if precision == "fp32":
        return contextlib.nullcontext()
    raise ValueError(f"precision must be fp32 or fp16, got {precision!r}")


def _load_state(path: Path):
    import torch

    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/setup_dgx.sh first")
    return torch.load(path, map_location="cpu")


class UnetSingleCoil:
    uses_gpu = True

    def load(self, device):
        import torch
        from fastmri.models import Unet

        self.device = torch.device(device)
        self.model = Unet(in_chans=1, out_chans=1, chans=256, num_pool_layers=4, drop_prob=0.0)
        self.model.load_state_dict(_load_state(WEIGHTS_DIR / UNET_SC_WEIGHTS))
        self.model = self.model.eval().to(self.device)
        return self

    def prepare(self, sd: SliceData, accel: int, cf: float):
        import fastmri
        import torch
        from fastmri.data import transforms as T

        mask, _ = column_mask(sd.kspace.shape[-1], accel, cf, sd.ref.fname)
        k = T.to_tensor(sd.kspace)                                 # (H, W, 2)
        k = k * torch.from_numpy(mask).view(1, -1, 1)
        image = fastmri.ifft2c(k)
        image = T.complex_center_crop(image, (320, 320))
        image = fastmri.complex_abs(image)
        image, mean, std = T.normalize_instance(image, eps=1e-11)
        image = image.clamp(-6, 6)
        return {"image": image[None, None].to(self.device), "mean": float(mean), "std": float(std)}

    def run(self, prep, steps: int, precision: str, seed: int):
        import torch

        with torch.no_grad(), autocast_ctx(precision):
            out = self.model(prep["image"])
        recon = out.float().squeeze().cpu().numpy() * prep["std"] + prep["mean"]
        return recon.astype(np.float32), 1


class VarNetMultiCoil:
    uses_gpu = True

    def load(self, device):
        import torch
        from fastmri.models import VarNet

        self.device = torch.device(device)
        self.model = VarNet(num_cascades=12, pools=4, chans=18, sens_pools=4, sens_chans=8)
        self.model.load_state_dict(_load_state(WEIGHTS_DIR / VARNET_MC_WEIGHTS))
        self.model = self.model.eval().to(self.device)
        return self

    def prepare(self, sd: SliceData, accel: int, cf: float):
        import torch
        from fastmri.data import transforms as T

        mask, _ = column_mask(sd.kspace.shape[-1], accel, cf, sd.ref.fname)
        k = T.to_tensor(sd.kspace)                                 # (C, H, W, 2)
        m = torch.from_numpy(mask).view(1, 1, -1, 1)
        masked = (k * m)[None].to(self.device)                     # (1, C, H, W, 2)
        mask_t = m[None].to(torch.bool).to(self.device)            # (1, 1, 1, W, 1)
        return {"kspace": masked, "mask": mask_t}

    def run(self, prep, steps: int, precision: str, seed: int):
        import torch
        from fastmri.data import transforms as T

        with torch.no_grad(), autocast_ctx(precision):
            out = self.model(prep["kspace"], prep["mask"])         # (1, H, W) RSS image
        out = T.center_crop(out.float(), (320, 320))
        return out.squeeze().cpu().numpy().astype(np.float32), 12  # 12 cascades = 12 network passes
