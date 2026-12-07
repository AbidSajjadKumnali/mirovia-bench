"""Score-MRI (Chung & Ye, Medical Image Analysis 2022), official code HJ-harry/score-MRI.

We call the authors' own samplers; nothing in their algorithm is changed:

* Single-coil: ``sampling.get_pc_fouriercs_RI`` (Algorithm 3 of the paper).
  Per step: corrector + predictor, each on real and imaginary parts = 4 network
  passes.
* Multi-coil: ``sampling.get_pc_fouriercs_RI_coil_SENSE`` (Algorithm 5, "hybrid").
  Per step it loops over all 15 coils, real and imaginary, predictor and
  corrector = 60 network passes, plus a SENSE (Kaczmarz) step every ``m_steps``.

Network passes are counted with a forward hook, not assumed.

Two deliberate differences from the authors' demo scripts, both documented in
the paper's methods section:
1. Images are scaled by their own maximum magnitude (phase untouched); the
   demo's ``normalize_complex`` rescales the phase, which would change the data.
2. Coil maps are estimated with ESPIRiT from the *undersampled* k-space centre
   (the demo uses fully sampled k-space, which a real scan would not have).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np

from mirovia_bench.data import SliceData, complex_image_320
from mirovia_bench.masks import column_mask
from mirovia_bench.methods.fastmri_nets import autocast_ctx

SCORE_MRI_DIR = Path(os.environ.get("SCORE_MRI_DIR", "third_party/score-MRI"))
CKPT = Path(os.environ.get("SCORE_MRI_CKPT", SCORE_MRI_DIR / "weights" / "checkpoint_95.pth"))
SNR = 0.16  # authors' default


def _import_score_mri():
    if not SCORE_MRI_DIR.exists():
        raise FileNotFoundError(f"{SCORE_MRI_DIR} missing: run scripts/setup_dgx.sh first")
    path = str(SCORE_MRI_DIR.resolve())
    if path not in sys.path:
        sys.path.insert(0, path)
    os.environ.setdefault("TQDM_DISABLE", "1")
    mods = {name: importlib.import_module(name) for name in (
        "sampling", "sde_lib", "utils", "models.utils", "models.ema", "models.ncsnpp")}
    mods["config"] = importlib.import_module(
        "configs.ve.fastmri_knee_320_ncsnpp_continuous").get_config()
    return mods


class _ScoreBase:
    uses_gpu = True

    def load(self, device):
        import torch

        self.m = _import_score_mri()
        cfg = self.m["config"]
        cfg.device = torch.device(device)
        self.device = cfg.device
        mutils, ema_mod, utils = self.m["models.utils"], self.m["models.ema"], self.m["utils"]
        model = mutils.create_model(cfg)
        ema = ema_mod.ExponentialMovingAverage(model.parameters(), decay=cfg.model.ema_rate)
        state = dict(step=0, model=model, ema=ema)
        if not CKPT.exists():
            raise FileNotFoundError(f"{CKPT} missing: run scripts/setup_dgx.sh first")
        state = utils.restore_checkpoint(str(CKPT), state, cfg.device, skip_sigma=True)
        ema.copy_to(model.parameters())
        self.model = model.eval()
        self.scaler = utils.get_data_scaler(cfg)
        self.inverse_scaler = utils.get_data_inverse_scaler(cfg)
        self.nfe = 0

        def _count(_module, _inputs):
            self.nfe += 1

        self.model.register_forward_pre_hook(_count)
        return self

    def _sde(self, steps: int):
        cfg = self.m["config"]
        return self.m["sde_lib"].VESDE(sigma_min=cfg.model.sigma_min,
                                       sigma_max=cfg.model.sigma_max, N=steps)

    def _mask_tensor(self, fname: str, accel: int, cf: float, shape):
        import torch

        mask, num_low = column_mask(320, accel, cf, fname)
        m = torch.zeros(shape, dtype=torch.float32)
        m[..., :] = torch.from_numpy(mask)
        return m.to(self.device), num_low


class ScoreMRISingleCoil(_ScoreBase):
    def prepare(self, sd: SliceData, accel: int, cf: float):
        import torch

        img = complex_image_320(sd)                       # (320, 320) complex
        scale = float(np.abs(img).max())
        x = torch.from_numpy((img / scale).astype(np.complex64)).view(1, 1, 320, 320).to(self.device)
        mask, _ = self._mask_tensor(sd.ref.fname, accel, cf, (1, 1, 320, 320))
        u = self.m["utils"]
        fy = u.fft2(x) * mask
        return {"fy": fy, "mask": mask, "data": self.scaler(u.ifft2(fy)), "scale": scale}

    def run(self, prep, steps: int, precision: str, seed: int):
        import torch

        s = self.m["sampling"]
        torch.manual_seed(seed)
        pc = s.get_pc_fouriercs_RI(self._sde(steps), s.ReverseDiffusionPredictor,
                                   s.LangevinCorrector, self.inverse_scaler, snr=SNR,
                                   n_steps=1, probability_flow=False,
                                   continuous=self.m["config"].training.continuous, denoise=True)
        self.nfe = 0
        with torch.no_grad(), autocast_ctx(precision):
            x = pc(self.model, prep["data"], prep["mask"], Fy=prep["fy"])
        recon = torch.abs(x).float().squeeze().cpu().numpy() * prep["scale"]
        return recon.astype(np.float32), self.nfe


class ScoreMRIMultiCoilHybrid(_ScoreBase):
    def __init__(self, m_steps: int = 50, start_lamb: float = 1.0, end_lamb: float = 0.2):
        self.m_steps = m_steps
        self.start_lamb, self.end_lamb = start_lamb, end_lamb

    def prepare(self, sd: SliceData, accel: int, cf: float):
        import sigpy.mri as mr
        import torch

        img = complex_image_320(sd)                       # (C, 320, 320) complex
        if img.shape[0] != 15:
            raise ValueError(f"Score-MRI hybrid sampler is written for 15 coils, got {img.shape[0]}")
        scale = float(np.sqrt((np.abs(img) ** 2).sum(0)).max())
        x = torch.from_numpy((img / scale).astype(np.complex64)).view(1, 15, 320, 320).to(self.device)
        mask, num_low = self._mask_tensor(sd.ref.fname, accel, cf, (1, 15, 320, 320))
        u = self.m["utils"]
        under_k = u.fft2_m(x) * mask
        sens = mr.app.EspiritCalib(under_k.squeeze(0).cpu().numpy(),
                                   calib_width=max(num_low, 8), show_pbar=False).run()
        sens = torch.from_numpy(np.asarray(sens, dtype=np.complex64)).view(1, 15, 320, 320).to(self.device)
        return {"y": under_k, "mask": mask, "sens": sens,
                "data": self.scaler(u.ifft2_m(under_k)), "scale": scale}

    def run(self, prep, steps: int, precision: str, seed: int):
        import torch

        s, u = self.m["sampling"], self.m["utils"]
        torch.manual_seed(seed)
        pc = s.get_pc_fouriercs_RI_coil_SENSE(
            self._sde(steps), s.ReverseDiffusionPredictor, s.LangevinCorrector,
            self.inverse_scaler, snr=SNR, n_steps=1, m_steps=self.m_steps,
            mask=prep["mask"], sens=prep["sens"],
            lamb_schedule=u.lambda_schedule_linear(start_lamb=self.start_lamb, end_lamb=self.end_lamb),
            probability_flow=False, continuous=self.m["config"].training.continuous, denoise=True)
        self.nfe = 0
        with torch.no_grad(), autocast_ctx(precision):
            x = pc(self.model, prep["data"], y=prep["y"])
        rss = torch.sqrt((torch.abs(x).float() ** 2).sum(1)).squeeze().cpu().numpy() * prep["scale"]
        return rss.astype(np.float32), self.nfe
