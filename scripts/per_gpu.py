"""Energy per network evaluation broken down by GPU, to explain small differences between tracks.

    python scripts/per_gpu.py results/paper1_sc results/paper1_mc
Prints, per track and GPU: number of DDS FP32 energy runs, median J per NFE, seconds per NFE,
mean power, idle power, SM clock and temperature.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    dirs = sys.argv[1:] or ["results/paper1_sc", "results/paper1_mc"]
    files = [f for d in dirs for f in sorted(Path(d).glob("worker*.csv"))]
    if not files:
        raise SystemExit(f"no worker*.csv in {dirs}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[(d.status == "ok") & (d.energy_source == "counter") & d.method.str.startswith("dds")
          & (d.precision == "fp32") & (d.nfe > 0)].copy()
    d["j_per_nfe"] = d.energy_dynamic_j / d.nfe
    d["s_per_nfe"] = d.seconds / d.nfe
    g = d.groupby(["track", "gpu_nvml_index"]).agg(
        runs=("j_per_nfe", "size"), j_per_nfe=("j_per_nfe", "median"), s_per_nfe=("s_per_nfe", "median"),
        mean_power_w=("mean_power_w", "median"), idle_w=("idle_power_w", "median"),
        sm_mhz=("sm_mhz", "median"), temp_c=("temp_c", "median"))
    print(g.round(3).to_string())
    print("\nper track (all GPUs):")
    print(d.groupby("track")[["j_per_nfe", "s_per_nfe", "mean_power_w"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
