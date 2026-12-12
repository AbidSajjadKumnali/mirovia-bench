"""Check our DDS adapter on the authors' own sample slices before the benchmark.

    python scripts/check_dds_sample.py --gpu 0 --steps 50 --slices 3

Uses third_party/DDS/indist_samples (the authors' fastMRI knee slices and coil
maps). For each slice it simulates R=4 / R=8 undersampling with our masks and
reconstructs with our DDS code under several image scalings:

* "theirs":   the data exactly as the authors store it (scale 1),
* "zf p99":   zero-filled image scaled so its 99th-percentile |x| = 1 (our method),
* "zf max":   zero-filled image scaled so its max |x| = the median max of their slices.

It prints how their slices are normalised (max and percentiles of |x|) and the
PSNR/SSIM of each choice. The scaling with the best PSNR, and close to
"theirs", is the one to use (methods option ``norm_target``).
"""
from __future__ import annotations

import argparse
import glob
import os
import time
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

    from mirovia_bench.metrics import psnr, ssim
    from mirovia_bench.methods import dds as M

    root = sorted(glob.glob("third_party/DDS/indist_samples/**/slice", recursive=True))
    if not root:
        raise SystemExit("no DDS sample data: rerun scripts/setup_dgx.sh")
    sdir = Path(root[0])
    files = sorted(os.listdir(sdir))
    mags = np.stack([np.abs(np.load(sdir / f)) for f in files])
    p = lambda q: np.percentile(mags.reshape(len(files), -1), q, axis=1)
    print(f"{len(files)} sample slices in {sdir.parent}")
    print(f"  |x| max     : median {np.median(mags.max((1, 2))):.3f}")
    for q in (95, 99, 99.5, 99.9):
        print(f"  |x| p{q:<5}: median {np.median(p(q)):.3f}  (min {p(q).min():.3f}, max {p(q).max():.3f})")
    med_max = float(np.median(mags.max((1, 2))))

    dev = args.device
    meth = M.DDSMultiCoil().load(dev)
    u, mri = meth.m.utils, meth.m.mri
    picks = files[len(files) // 2 - args.slices // 2:][: args.slices]   # central slices
    rows = []
    for accel, cf in ((4, 0.08), (8, 0.04)):
        for f in picks:
            x = torch.from_numpy(np.load(sdir / f).astype(np.complex64)).view(1, 1, 320, 320).to(dev)
            mps = torch.from_numpy(np.load(sdir.parent / "mps" / f).astype(np.complex64))
            mps = mps.view(1, -1, 320, 320).to(dev)
            mask, _ = meth._mask(f, accel, cf)
            A = mri.MulticoilMRI(320, mask, mps)
            y0 = A.A(x)
            zf = A.AT(y0)
            zf_max = float(torch.abs(zf).max())
            gt = torch.abs(x).squeeze().cpu().numpy()
            for label, scale in (("theirs", 1.0), ("zf p99", M.zf_scale(zf, 1.0)), ("zf max", zf_max / med_max)):
                y = y0 / scale
                prep = {"y": y, "mask": mask, "sens": mps, "A": A, "ATy": A.AT(y), "scale": scale}
                t0 = time.time()
                rec, nfe = meth.run(prep, args.steps, "fp32", seed=0)
                secs = time.time() - t0
                # compare the SENSE-combined image (what the sample stores), not RSS
                rec_c = np.abs(meth._sense_image.cpu().numpy()).squeeze() * scale
                rows.append((accel, f, label, psnr(gt, rec_c, gt.max()), ssim(gt, rec_c, gt.max()), nfe, secs))
                print(f"R={accel} {f} {label:>8}: PSNR {rows[-1][3]:6.2f} dB  SSIM {rows[-1][4]:.4f}  "
                      f"NFE {nfe}  {secs:5.1f} s")
    print("\nMean PSNR by scaling and R:")
    for accel in (4, 8):
        for label in dict.fromkeys(r[2] for r in rows):
            v = [r[3] for r in rows if r[0] == accel and r[2] == label]
            print(f"  R={accel} {label:>8}: {np.mean(v):6.2f} dB")


if __name__ == "__main__":
    main()
