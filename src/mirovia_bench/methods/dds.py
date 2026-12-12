"""DDS: Decomposed Diffusion Sampler (Chung, Lee & Ye, ICLR 2024), official code HJ-harry/DDS.

We use the authors' network definition (``guided_diffusion``), MRI operators
(``physics.mri.MulticoilMRI``) and conjugate-gradient routine (``utils.CG``)
unchanged, and re-state their sampling loop from ``solver_2d.Diffusion.dds``
without the per-step PNG saving (which would distort timing and energy):

* DDIM schedule over ``steps`` evenly spaced timesteps of the 1000-step VP-SDE;
  one network pass per step (counted with a forward hook, not assumed).
* Tweedie estimate of x0, then data consistency:
  multi-coil: ``n_cg`` CG iterations on (I + gamma A^H A) x = x0 + gamma A^H y
  (the authors' noisy-measurement branch, sigma_y > 0, as in eval_MRI_multi.sh);
  single-coil: x0 - A^+(A x0 - y), the authors' single-coil update.
* eta = 0.85, n_cg = 5, gamma = 1.0: the authors' defaults.

Choices of ours, documented in the paper's methods section:

1. Scaling. The authors' training images have their 99th-percentile magnitude
   at exactly 1 (checked on their sample slices with scripts/check_dds_sample.py).
   We scale so the *zero-filled* image's 99th-percentile magnitude is
   ``norm_target`` (default 1.0): computed from undersampled data only, phase
   untouched.
2. Coil maps (multi-coil). ESPIRiT (sigpy) on the undersampled k-space centre.
3. Output (multi-coil). The DDS image is mapped back to coil k-space, the
   measured lines are put back, and the root-sum-of-squares image is returned,
   so it is directly comparable with fastMRI's ``reconstruction_rss`` (as
   E2E-VarNet's output is).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mirovia_bench.data import SliceData, complex_image_320
from mirovia_bench.masks import column_mask
from mirovia_bench.methods.fastmri_nets import autocast_ctx

DDS_DIR = Path(os.environ.get("DDS_DIR", "third_party/DDS"))
CKPT = Path(os.environ.get("DDS_CKPT", DDS_DIR / "exp" / "vp" / "fastmri_knee_320_complex_1m.pt"))

# configs/vp/fastmri_knee_320_complex.yml of the official repository
MODEL_CFG = dict(
    type="openai", in_channels=2, out_channels=4, num_channels=256, num_heads=4,
    num_res_blocks=1, attention_resolutions="16", dropout=0.0, resamp_with_conv=True,
    learn_sigma=True, use_scale_shift_norm=True, use_fp16=False, resblock_updown=True,
    num_heads_upsample=-1, var_type="fixedsmall", num_head_channels=64, image_size=320,
    class_cond=False, use_new_attention_order=False,
)
BETA_START, BETA_END, T_TRAIN = 0.0001, 0.02, 1000


def _import_dds():
    if not DDS_DIR.exists():
        raise FileNotFoundError(f"{DDS_DIR} missing: run scripts/setup_dgx.sh first")
    path = str(DDS_DIR.resolve())
    if path not in sys.path:
        sys.path.insert(0, path)
    return SimpleNamespace(
        script_util=importlib.import_module("guided_diffusion.script_util"),
        mri=importlib.import_module("physics.mri"),
        utils=importlib.import_module("utils"),
    )


def zf_scale(zf, norm_target: float = 1.0) -> float:
    """Scale that puts the 99th percentile of |zero-filled image| at norm_target."""
    import torch

    return float(torch.quantile(torch.abs(zf).flatten().float(), 0.99)) / norm_target


def compute_alpha(betas, t):
    """Same as the authors' compute_alpha: alpha_bar at t, with alpha_bar(-1) = 1."""
    import torch

    b = torch.cat([torch.zeros(1, device=betas.device), betas], dim=0)
    return (1 - b).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)


class _DDSBase:
    uses_gpu = True

    def __init__(self, eta: float = 0.85, n_cg: int = 5, gamma: float = 1.0, norm_target: float = 1.0):
        self.eta, self.n_cg, self.gamma, self.norm_target = eta, n_cg, gamma, norm_target

    def load(self, device):
        import torch

        self.m = _import_dds()
        self.device = torch.device(device)
        model = self.m.script_util.create_model(**MODEL_CFG)
        if not CKPT.exists():
            raise FileNotFoundError(f"{CKPT} missing: run scripts/setup_dgx.sh first")
        model.load_state_dict(torch.load(CKPT, map_location="cpu"))
        self.model = model.to(self.device).eval()
        betas = np.linspace(BETA_START, BETA_END, T_TRAIN, dtype=np.float64)
        self.betas = torch.from_numpy(betas).float().to(self.device)
        self.nfe = 0

        def _count(_module, _inputs):
            self.nfe += 1

        self.model.register_forward_pre_hook(_count)
        return self

    def _mask(self, fname: str, accel: int, cf: float):
        import torch

        mask, num_low = column_mask(320, accel, cf, fname)
        m = torch.zeros((1, 1, 320, 320), dtype=torch.float32)
        m[..., :] = torch.from_numpy(mask)
        return m.to(self.device), num_low

    def _data_consistency(self, x0c, prep):
        raise NotImplementedError

    def _finish(self, x0c, prep):
        raise NotImplementedError

    def run(self, prep, steps: int, precision: str, seed: int):
        import torch

        u = self.m.utils
        torch.manual_seed(seed)
        skip = T_TRAIN // steps
        times = list(range(0, T_TRAIN, skip))
        times_next = [-1] + times[:-1]
        self.nfe = 0
        with torch.no_grad():
            xt = torch.randn(1, 2, 320, 320, device=self.device)
            for i, j in zip(reversed(times), reversed(times_next)):
                t = torch.full((1,), float(i), device=self.device)
                at = compute_alpha(self.betas, torch.tensor([i], device=self.device))
                at_next = compute_alpha(self.betas, torch.tensor([j], device=self.device))
                with autocast_ctx(precision):
                    et = self.model(xt, t)
                et = et[:, : et.size(1) // 2].float()
                x0 = (xt - et * (1 - at).sqrt()) / at.sqrt()                # Tweedie
                x0_hat = u.nchw_comp_to_real(self._data_consistency(u.real_to_nchw_comp(x0), prep))
                c1 = (1 - at_next).sqrt() * self.eta
                c2 = (1 - at_next).sqrt() * ((1 - self.eta ** 2) ** 0.5)
                if j != 0:   # the authors' condition, kept as is
                    xt = at_next.sqrt() * x0_hat + c1 * torch.randn_like(x0_hat) + c2 * et
                else:
                    xt = x0_hat
            recon = self._finish(u.real_to_nchw_comp(xt), prep)
        return recon.astype(np.float32), self.nfe


class DDSSingleCoil(_DDSBase):
    def prepare(self, sd: SliceData, accel: int, cf: float):
        import torch

        u = _import_dds().utils
        img = complex_image_320(sd)                                       # (320, 320) complex
        x = torch.from_numpy(img.astype(np.complex64)).view(1, 1, 320, 320).to(self.device)
        mask, _ = self._mask(sd.ref.fname, accel, cf)
        y = u.fft2_m(x) * mask
        scale = zf_scale(u.ifft2_m(y), self.norm_target)                 # from undersampled data
        return {"y": y / scale, "mask": mask, "scale": scale}

    def _data_consistency(self, x0c, prep):
        u = self.m.utils
        return x0c - u.ifft2_m(u.fft2_m(x0c) * prep["mask"] - prep["y"])

    def _finish(self, xc, prep):
        import torch

        return torch.abs(xc).squeeze().cpu().numpy() * prep["scale"]


class DDSMultiCoil(_DDSBase):
    def prepare(self, sd: SliceData, accel: int, cf: float):
        import sigpy.mri as mr
        import torch

        u = _import_dds().utils
        mri = _import_dds().mri
        img = complex_image_320(sd)                                       # (C, 320, 320) complex
        n_coils = img.shape[0]
        x = torch.from_numpy(img.astype(np.complex64)).view(1, n_coils, 320, 320).to(self.device)
        mask, num_low = self._mask(sd.ref.fname, accel, cf)
        y = u.fft2_m(x) * mask                                            # (1, C, 320, 320)
        sens = mr.app.EspiritCalib(y.squeeze(0).cpu().numpy(), calib_width=max(num_low, 8),
                                   show_pbar=False).run()
        sens = torch.from_numpy(np.asarray(sens, dtype=np.complex64)).view(1, n_coils, 320, 320).to(self.device)
        A = mri.MulticoilMRI(320, mask, sens)
        scale = zf_scale(A.AT(y), self.norm_target)                      # from undersampled data
        y = y / scale
        return {"y": y, "mask": mask, "sens": sens, "A": A, "ATy": A.AT(y), "scale": scale}

    def _data_consistency(self, x0c, prep):
        A, g = prep["A"], self.gamma
        bcg = x0c + g * prep["ATy"]
        return self.m.utils.CG(lambda z: z + g * A.AT(A.A(z)), bcg, x0c, n_inner=self.n_cg)

    def _finish(self, xc, prep):
        import torch

        u, m = self.m.utils, prep["mask"]
        self._sense_image = xc.detach()                                   # kept for checks
        k = u.fft2_m(prep["sens"] * xc)                                  # predicted coil k-space
        k = m * prep["y"] + (1 - m) * k                                   # keep measured lines
        rss = torch.sqrt((torch.abs(u.ifft2_m(k)) ** 2).sum(1))
        return rss.squeeze().cpu().numpy() * prep["scale"]
