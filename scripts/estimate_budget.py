"""Estimate the full sweep's GPU time from the Friday smoke run.

    python scripts/estimate_budget.py --smoke results/smoke --config configs/paper1.yaml --gpus 4

Uses measured seconds per network evaluation for each method and precision,
then sums over the full job grid (including repeats and warm-ups) and divides
by the number of GPUs. Decide the Saturday grid from this number, not a guess.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from mirovia_bench.runner import build_jobs, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", type=int, required=True)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(f) for f in Path(args.smoke).glob("worker*.csv")])
    df = df[df["status"] == "ok"]
    per_nfe, per_run = {}, {}
    for (method, precision), g in df.groupby(["method", "precision"]):
        g = g[g["nfe"] > 0]
        if len(g):
            per_nfe[(method, precision)] = float((g["seconds"] / g["nfe"]).median())
        per_run[(method, precision)] = float(df[(df.method == method) & (df.precision == precision)]["seconds"].median())

    nfe_per_step = {"scoremri_sc": 4, "scoremri_mc": 60, "dds_sc": 1, "dds_mc": 1}
    totals = defaultdict(float)
    missing = set()
    for job in build_jobs(load_config(args.config)):
        k = (job.method, job.precision)
        if job.method in nfe_per_step:
            if k not in per_nfe:
                missing.add(k)
                continue
            secs = per_nfe[k] * nfe_per_step[job.method] * job.steps
        else:
            secs = per_run.get(k, 0.0)
        totals[job.method] += secs * job.repeats

    for k in sorted(missing):
        print(f"no smoke timing for {k}: add it to configs/smoke.yaml")
    total = sum(totals.values())
    for m, s in sorted(totals.items(), key=lambda x: -x[1]):
        print(f"{m:15s} {s / 3600:7.2f} GPU-hours")
    print(f"TOTAL {total / 3600:.2f} GPU-hours  ->  about {total / 3600 / args.gpus:.2f} h on {args.gpus} GPUs")


if __name__ == "__main__":
    main()
