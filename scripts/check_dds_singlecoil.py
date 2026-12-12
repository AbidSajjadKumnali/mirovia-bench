"""Is single-coil DDS limited by our code or by the data? One-minute check.

    python scripts/check_dds_singlecoil.py --gpu 0 --steps 50 --slices 3

Runs our DDS single-coil path (hard data consistency on a single Fourier
encoding) on the authors' own sample images (SENSE-combined knee images, the
kind the model was trained on), and prints zero-filled and DDS PSNR side by
side. If DDS clearly beats zero-filled here but not on fastMRI's emulated
single-coil data, the gap is a data mismatch, not a code error.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--slices", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))

    import torch

    from mirovia_bench.methods import dds as M
    from mirovia_bench.metrics import psnr, ssim

    sdir = Path(sorted(glob.glob("third_party/DDS/indist_samples/**/slice", recursive=True))[0])
    files = sorted(os.listdir(sdir))
    picks = files[len(files) // 2 - args.slices // 2:][: args.slices]
    meth = M.DDSSingleCoil().load(args.device)
    u = meth.m.utils
    for accel, cf in ((4, 0.08), (8, 0.04)):
        zf_p, dds_p, zf_s, dds_s = [], [], [], []
        for f in picks:
            x = torch.from_numpy(np.load(sdir / f).astype(np.complex64)).view(1, 1, 320, 320).to(args.device)
            mask, _ = meth._mask(f, accel, cf)
            y = u.fft2_m(x) * mask
            zf = u.ifft2_m(y)
            scale = M.zf_scale(zf, meth.norm_target)
            prep = {"y": y / scale, "mask": mask, "scale": scale}
            rec, nfe = meth.run(prep, args.steps, "fp32", seed=0)
            gt = torch.abs(x).squeeze().cpu().numpy()
            zfm = torch.abs(zf).squeeze().cpu().numpy()
            zf_p.append(psnr(gt, zfm, gt.max())); dds_p.append(psnr(gt, rec, gt.max()))
            zf_s.append(ssim(gt, zfm, gt.max())); dds_s.append(ssim(gt, rec, gt.max()))
            print(f"R={accel} {f}: zero-filled {zf_p[-1]:.2f} dB / {zf_s[-1]:.3f}   "
                  f"DDS-{args.steps} {dds_p[-1]:.2f} dB / {dds_s[-1]:.3f}")
        print(f"  R={accel} MEAN: zero-filled {np.mean(zf_p):.2f} dB, SSIM {np.mean(zf_s):.3f}   "
              f"DDS {np.mean(dds_p):.2f} dB, SSIM {np.mean(dds_s):.3f}")


if __name__ == "__main__":
    main()
