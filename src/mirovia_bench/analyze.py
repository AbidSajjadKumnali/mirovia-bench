"""Turn the workers' CSV files into the paper's tables and figures.

    python -m mirovia_bench.analyze results/paper1_sc results/paper1_mc --out results/paper1

Reads worker*.csv from every folder given and writes into --out (default: the
only folder given):
* ``summary.csv``   one row per (track, method, R, steps, precision): medians and
  subject-level bootstrap 95% CIs of PSNR/SSIM, median energy and time per slice.
* ``energy_fit.csv``  slope of log(energy) vs log(NFE) per diffusion method.
* ``pareto_<track>_R<R>.png``  energy per slice vs PSNR (the paper's main figure).
* ``energy_vs_nfe.png``
* ``report.md``     counts of runs, errors and runs excluded for GPU sharing.

Quality uses repeat 0 of every slice. Energy and time use all repeats of runs
that had no other process on the GPU. Confidence intervals resample *volumes*,
not slices, because slices of one knee are not independent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

GROUP = ["track", "method", "accel", "steps", "precision"]


def load(*results_dirs: Path) -> pd.DataFrame:
    files = [f for d in results_dirs for f in sorted(Path(d).glob("worker*.csv"))]
    if not files:
        raise SystemExit(f"no worker*.csv in {', '.join(map(str, results_dirs))}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def bootstrap_ci(per_volume: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of the mean over volumes."""
    per_volume = np.asarray(per_volume, dtype=float)
    per_volume = per_volume[np.isfinite(per_volume)]
    if per_volume.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, per_volume.size, size=(n_boot, per_volume.size))
    means = per_volume[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy()
    quality = ok[ok["rep"] == 0]
    clean = ok[(ok["other_procs"] <= 0) | ok["other_procs"].isna()]
    energy_groups = {k: g for k, g in clean.groupby(GROUP)}
    rows = []
    for key, q in quality.groupby(GROUP):
        e = energy_groups.get(key, clean.iloc[0:0])
        row = dict(zip(GROUP, key))
        row["slices"] = len(q)
        row["volumes"] = q["fname"].nunique()
        for metric in ("psnr", "ssim", "nmse"):
            per_vol = q.groupby("fname")[metric].mean().to_numpy()
            row[f"{metric}_mean"] = float(np.mean(per_vol))
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = bootstrap_ci(per_vol)
        row["nfe"] = float(q["nfe"].median())
        row["seconds_median"] = float(e["seconds"].median()) if len(e) else np.nan
        row["energy_dynamic_j_median"] = float(e["energy_dynamic_j"].median()) if len(e) else np.nan
        row["energy_total_j_median"] = float(e["energy_total_j"].median()) if len(e) else np.nan
        row["energy_dynamic_j_iqr"] = (float(e["energy_dynamic_j"].quantile(0.75)
                                             - e["energy_dynamic_j"].quantile(0.25)) if len(e) else np.nan)
        row["energy_runs"] = len(e)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(GROUP)


def energy_fit(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (track, method, precision), g in summary.groupby(["track", "method", "precision"]):
        g = g[(g["nfe"] > 0) & (g["energy_dynamic_j_median"] > 0)]
        if g["nfe"].nunique() < 3:
            continue
        slope, intercept = np.polyfit(np.log(g["nfe"]), np.log(g["energy_dynamic_j_median"]), 1)
        rows.append(dict(track=track, method=method, precision=precision, points=len(g),
                         loglog_slope=slope, joules_per_nfe=float(np.exp(intercept))))
    return pd.DataFrame(rows)


def pareto_front(points: pd.DataFrame) -> pd.DataFrame:
    """Configurations not beaten on both lower energy and higher PSNR."""
    pts = points.sort_values("energy_dynamic_j_median")
    front, best = [], -np.inf
    for _, r in pts.iterrows():
        if r["psnr_mean"] > best:
            front.append(r)
            best = r["psnr_mean"]
    return pd.DataFrame(front)


def plot(summary: pd.DataFrame, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    gpu = summary[summary["energy_dynamic_j_median"].notna() & (summary["energy_dynamic_j_median"] > 0)]
    for (track, accel), g in gpu.groupby(["track", "accel"]):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for (method, precision), m in g.groupby(["method", "precision"]):
            m = m.sort_values("energy_dynamic_j_median")
            ax.errorbar(m["energy_dynamic_j_median"], m["psnr_mean"],
                        yerr=[m["psnr_mean"] - m["psnr_ci_low"], m["psnr_ci_high"] - m["psnr_mean"]],
                        marker="o", capsize=3, label=f"{method} ({precision})")
            for _, r in m.iterrows():
                if r["steps"] > 0:
                    ax.annotate(f"N={int(r['steps'])}", (r["energy_dynamic_j_median"], r["psnr_mean"]),
                                textcoords="offset points", xytext=(4, 4), fontsize=7)
        front = pareto_front(g)
        ax.plot(front["energy_dynamic_j_median"], front["psnr_mean"], "k--", lw=1, label="Pareto front")
        ax.set_xscale("log")
        ax.set_xlabel("GPU energy per slice (J, idle-subtracted, log scale)")
        ax.set_ylabel("PSNR (dB), mean over volumes, 95% CI")
        ax.set_title(f"{track}, R = {accel}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        p = out / f"pareto_{track}_R{accel}.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)

    diff = gpu[gpu["nfe"] > 1]
    if len(diff):
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for (track, method, precision), m in diff.groupby(["track", "method", "precision"]):
            m = m.sort_values("nfe")
            ax.plot(m["nfe"], m["energy_dynamic_j_median"], marker="o", label=f"{track}/{method} ({precision})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Network evaluations per slice (log)")
        ax.set_ylabel("GPU energy per slice (J, log)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        p = out / "energy_vs_nfe.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)
    return paths


def report(df: pd.DataFrame, summary: pd.DataFrame, fit: pd.DataFrame, out: Path) -> Path:
    ok = df[df["status"] == "ok"]
    errors = df[df["status"] == "error"]
    shared = ok[ok["other_procs"] > 0]
    lines = [
        "# Run report", "",
        f"* Rows OK: {len(ok)}; errors: {len(errors)}; runs excluded from energy (GPU shared): {len(shared)}",
        f"* GPUs: {sorted(ok['gpu_nvml_index'].dropna().unique().tolist())}",
        f"* Energy source counts: {ok['energy_source'].value_counts().to_dict()}", "",
    ]
    if len(errors):
        lines += ["## Errors (first per job)", ""]
        for _, r in errors.drop_duplicates("job_key").head(20).iterrows():
            lines.append(f"* `{r['job_key']}`: {r['error']}")
        lines.append("")
    lines += ["## Summary", "", summary.round(4).to_markdown(index=False), ""]
    if len(fit):
        lines += ["## Energy vs network evaluations", "", fit.round(4).to_markdown(index=False), ""]
    p = out / "report.md"
    p.write_text("\n".join(lines))
    return p


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Tables and figures from benchmark CSVs")
    ap.add_argument("results_dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.out is None and len(args.results_dirs) > 1:
        sys.exit("several result folders: say where to write with --out")
    out = args.out or args.results_dirs[0]
    out.mkdir(parents=True, exist_ok=True)
    df = load(*args.results_dirs)
    summary = summarise(df)
    summary.to_csv(out / "summary.csv", index=False)
    fit = energy_fit(summary)
    fit.to_csv(out / "energy_fit.csv", index=False)
    figs = plot(summary, out)
    rep = report(df, summary, fit, out)
    print(f"wrote {out / 'summary.csv'}, {out / 'energy_fit.csv'}, {rep}")
    for f in figs:
        print(f"figure: {f}")


if __name__ == "__main__":
    main()
