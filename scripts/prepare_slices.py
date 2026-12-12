"""Choose the evaluation slices once, check the data, and save the slice lists.

    python scripts/prepare_slices.py \
        --singlecoil /raid/abid-dataset/fastmri/singlecoil_val \
        --multicoil  /raid/abid-dataset/fastmri/multicoil_val \
        --volumes 10 --slices-per-volume 4

Either track can be given alone (e.g. single-coil while multi-coil downloads).

For every chosen slice it rebuilds the image from k-space and compares it with
the stored fastMRI target. If they differ, the k-space convention or crop is
wrong and every metric would be wrong, so the script stops.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from mirovia_bench import data as D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--singlecoil")
    ap.add_argument("--multicoil")
    ap.add_argument("--volumes", type=int, default=10)
    ap.add_argument("--slices-per-volume", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    if not (args.singlecoil or args.multicoil):
        ap.error("give --singlecoil and/or --multicoil")
    Path(args.out_dir).mkdir(exist_ok=True)
    for track, folder in (("singlecoil", args.singlecoil), ("multicoil", args.multicoil)):
        if not folder:
            continue
        refs = D.select_slices(folder, track, args.volumes, args.slices_per_volume, args.seed)
        worst = 0.0
        for ref in refs:
            worst = max(worst, D.check_target_consistency(D.load_slice(ref)))
        out = Path(args.out_dir) / f"slices_{track}.json"
        D.save_slice_list(refs, out)
        print(f"{track}: {len(refs)} slices from {len({r.fname for r in refs})} volumes -> {out} "
              f"(worst target mismatch {worst:.2e})")


if __name__ == "__main__":
    main()
