"""Cross-check our single-coil U-Net numbers against fastMRI's own data pipeline.

Why: our U-Net gains only ~0.5 dB over zero-filled at R=8, while it gains ~3 dB at R=4.
This runs the same leaderboard weights through fastMRI's UnetDataTransform + SliceDataset
(same RandomMaskFunc and per-file seed) and reports, per volume and R:
  (a) PSNR on our 4 slices, our definition (slice PSNR, maxval = volume 'max' attribute)
      -> must match results/paper1_sc if our pipeline is right;
  (b) fastMRI's volume-level PSNR over the whole volume (fastmri.evaluate.psnr, gt.max()).
If (a) matches and the R=8 gain stays small in (b), the weak R=8 result is the model's, not ours.

    python scripts/check_unet_official.py --slices data/slices_singlecoil.json [--volumes 10]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    import torch
    from fastmri import evaluate
    from fastmri.data import SliceDataset
    from fastmri.data import transforms as T
    from fastmri.data.subsample import RandomMaskFunc
    from fastmri.models import Unet

    from mirovia_bench.data import load_slice_list
    from mirovia_bench.methods.fastmri_nets import UNET_SC_WEIGHTS, WEIGHTS_DIR
    from mirovia_bench.metrics import psnr

    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", default="data/slices_singlecoil.json")
    ap.add_argument("--volumes", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import tempfile

    import h5py

    refs = load_slice_list(args.slices)
    data_dir = Path(refs[0].path).parent
    ours = defaultdict(set)
    for r in refs:
        ours[r.fname].add(r.slice_idx)
    names = sorted(ours)[: args.volumes]

    # report unreadable files in the folder (SliceDataset would stop on them)
    bad = []
    for f in sorted(data_dir.glob("*.h5")):
        try:
            with h5py.File(f, "r") as hf:
                hf["kspace"].shape
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{f.name}: {type(exc).__name__}")
    print(f"# unreadable files in {data_dir}: {len(bad)}")
    for b_ in bad:
        print(f"# {b_}")

    # point SliceDataset at our volumes only
    root = Path(tempfile.mkdtemp(prefix="unet_check_"))
    for n in names:
        (root / n).symlink_to(data_dir / n)

    model = Unet(in_chans=1, out_chans=1, chans=256, num_pool_layers=4, drop_prob=0.0)
    model.load_state_dict(torch.load(WEIGHTS_DIR / UNET_SC_WEIGHTS, map_location="cpu"))
    model = model.eval().to(args.device)

    gts = {}                              # true references (the transform's target is normalised and clipped)
    for name in names:
        with h5py.File(root / name, "r") as hf:
            gts[name] = hf["reconstruction_esc"][()].astype(np.float32)

    print("vol,R,ours4_zf,ours4_unet,ours4_gain,vol_zf,vol_unet,vol_gain,slices")
    for accel, cf in ((4, 0.08), (8, 0.04)):
        tf = T.UnetDataTransform("singlecoil", mask_func=RandomMaskFunc([cf], [accel]), use_seed=True)
        ds = SliceDataset(root=root, challenge="singlecoil", transform=tf, use_dataset_cache=False,
                          raw_sample_filter=lambda s: s.fname.name in names)
        vols = defaultdict(dict)          # fname -> slice -> (gt, zf, unet, maxval_attr)
        with torch.no_grad():
            for i in range(len(ds)):
                s = ds[i]
                out = model(s.image[None, None].to(args.device)).squeeze().cpu()
                mean, std = float(s.mean), float(s.std)
                unet = (out * std + mean).numpy()
                zf = (s.image * std + mean).numpy()      # clamped input, de-normalised
                vols[s.fname][int(s.slice_num)] = (gts[s.fname][int(s.slice_num)], zf, unet, float(s.max_value))
        for name in names:
            v = vols[name]
            idx = sorted(v)
            gt = np.stack([v[k][0] for k in idx]); zf = np.stack([v[k][1] for k in idx])
            un = np.stack([v[k][2] for k in idx])
            vz, vu = evaluate.psnr(gt, zf), evaluate.psnr(gt, un)
            mine = sorted(ours[name])
            oz = np.mean([psnr(v[k][0], v[k][1], v[k][3]) for k in mine])
            ou = np.mean([psnr(v[k][0], v[k][2], v[k][3]) for k in mine])
            print(f"{name},{accel},{oz:.2f},{ou:.2f},{ou - oz:+.2f},{vz:.2f},{vu:.2f},{vu - vz:+.2f},{len(idx)}",
                  flush=True)


if __name__ == "__main__":
    main()
