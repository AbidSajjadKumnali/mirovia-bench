"""Example-reconstruction figure for the paper (stays on the DGX; copy it with WinSCP/pscp).

Uses the reconstructions the runner saved (save_recon_slices) for the first volume of each
track. Rows: R=4 and R=8. Columns: reference, zero-filled, unrolled network, DDS-50, DDS-1000;
below each image its absolute error x5. PSNR (dB) in each panel.
fastMRI images may appear only in academic publications with the required citations:
never send this file through ntfy, GitHub or any public place.

    python scripts/recon_figure.py --track multicoil --results results/paper1_mc --out results/paper1/fig_recon_mc.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mirovia_bench.data import load_slice, load_slice_list
    from mirovia_bench.metrics import psnr

    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["multicoil", "singlecoil"], default="multicoil")
    ap.add_argument("--results", default="results/paper1_mc")
    ap.add_argument("--slices", default=None)
    ap.add_argument("--slice-pos", type=int, default=1, help="which of the saved slices (0-3)")
    ap.add_argument("--out", default="results/paper1/fig_recon_mc.pdf")
    args = ap.parse_args()

    tag = "mc" if args.track == "multicoil" else "sc"
    slices = args.slices or f"data/slices_{args.track}.json"
    ref = load_slice_list(slices)[args.slice_pos]
    sd = load_slice(ref)
    rdir = Path(args.results) / "recon"
    unrolled = "varnet_mc" if tag == "mc" else "unet_sc"
    cols = [("Zero-filled", f"zero_filled_{tag}", 0), ("E2E-VarNet" if tag == "mc" else "U-Net", unrolled, 0),
            ("DDS-50", f"dds_{tag}", 50), ("DDS-1000", f"dds_{tag}", 1000)]

    def load(method, accel, steps):
        f = rdir / f"{args.track}__{method}__R{accel}__N{steps}__fp32__{ref.fname}__{ref.slice_idx}.npy"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        return np.load(f)

    gt = sd.target
    vmax = np.percentile(gt, 99.5)
    fig, axes = plt.subplots(4, 5, figsize=(7.16, 6.0))
    for row, accel in enumerate((4, 8)):
        ai, ae = axes[2 * row], axes[2 * row + 1]
        ai[0].imshow(gt, cmap="gray", vmin=0, vmax=vmax)
        ai[0].set_title("Reference" if row == 0 else "", fontsize=7)
        ai[0].set_ylabel(f"R = {accel}", fontsize=8)
        ae[0].axis("off")
        for c, (label, method, steps) in enumerate(cols, start=1):
            x = load(method, accel, steps)
            p = psnr(gt, x, sd.maxval)
            ai[c].imshow(x, cmap="gray", vmin=0, vmax=vmax)
            ai[c].set_title(label if row == 0 else "", fontsize=7)
            ai[c].text(0.03, 0.04, f"{p:.2f} dB", color="yellow", fontsize=6, transform=ai[c].transAxes)
            ae[c].imshow(np.abs(x - gt) * 5, cmap="gray", vmin=0, vmax=vmax)
        for a in list(ai) + list(ae):
            a.set_xticks([]); a.set_yticks([])
    axes[1][1].set_ylabel("|error| x5", fontsize=7)
    fig.tight_layout(pad=0.3)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}  ({ref.fname}, slice {ref.slice_idx})")


if __name__ == "__main__":
    main()
