"""Per-volume PSNR with each scan's contrast, to see where a method helps or not.

    python scripts/per_volume.py results/paper1_sc results/paper1_mc

One row per (track, volume, R): the volume's acquisition (fastMRI h5 attribute
"acquisition", e.g. CORPD_FBK or CORPDFS_FBK) and the mean PSNR over its slices
for zero-filled, the unrolled network (FP32) and DDS (FP32) at 50 steps and at
the largest step count run. Prints compact CSV (fits a phone notification).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

UNROLLED = {"singlecoil": "unet_sc", "multicoil": "varnet_mc"}
ZF = {"singlecoil": "zero_filled_sc", "multicoil": "zero_filled_mc"}
DDS = {"singlecoil": "dds_sc", "multicoil": "dds_mc"}


def acquisition(track: str) -> dict:
    import h5py

    from mirovia_bench.data import load_slice_list

    out = {}
    p = Path(f"data/slices_{track}.json")
    if not p.exists():
        return out
    for ref in load_slice_list(p):
        if ref.fname in out:
            continue
        try:
            with h5py.File(ref.path, "r") as f:
                a = f.attrs.get("acquisition", "?")
                out[ref.fname] = a.decode() if isinstance(a, bytes) else str(a)
        except OSError:
            out[ref.fname] = "?"
    return out


def main(dirs):
    files = [f for d in dirs for f in Path(d).glob("worker*.csv")]
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[(df.status == "ok") & (df.rep == 0)]
    rows = []
    for track, t in df.groupby("track"):
        acq = acquisition(track)
        dds = t[(t.method == DDS[track]) & (t.precision == "fp32")]
        nmax = int(dds.steps.max()) if len(dds) else 0
        for (fname, accel), g in t.groupby(["fname", "accel"]):
            def m(sel):
                v = g[sel].psnr
                return round(float(v.mean()), 2) if len(v) else float("nan")
            rows.append(dict(track=track[:6], vol=fname.replace(".h5", "").replace("file", ""), acq=acq.get(fname, "?")
                             .replace("_FBK", ""), R=accel,
                             zf=m(g.method == ZF[track]),
                             unrolled=m((g.method == UNROLLED[track]) & (g.precision == "fp32")),
                             dds50=m((g.method == DDS[track]) & (g.precision == "fp32") & (g.steps == 50)),
                             **{f"dds{nmax}": m((g.method == DDS[track]) & (g.precision == "fp32") & (g.steps == nmax))}))
    out = pd.DataFrame(rows).sort_values(["track", "R", "acq", "vol"])
    print(out.to_csv(index=False).strip())


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/paper1_sc", "results/paper1_mc"])
