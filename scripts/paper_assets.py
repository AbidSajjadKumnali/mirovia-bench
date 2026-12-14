"""Make the paper's figures and LaTeX table rows from the benchmark summary.

    python scripts/paper_assets.py results/paper1/summary.csv --out paper_assets

Accepts either analyze.py's summary.csv or the compact CSV sent by
notify_results.py (columns track,method,accel,steps,prec,vol,psnr,lo,hi,ssim,
sec,J,J_iqr,n_E). Writes:
* fig_pareto_mc.pdf   energy vs PSNR, multi-coil, R=4 and R=8 side by side
* fig_energy_nfe.pdf  energy vs network evaluations (log-log), DDS
* fig_psnr_steps.pdf  PSNR vs DDS steps, with the unrolled network as a line
* table_mc.tex / table_sc.tex   rows for the paper's tables
* numbers.txt         derived numbers quoted in the text (ratios, gains, slopes)
Every number comes from the input file; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LONG = {"prec": "precision", "psnr": "psnr_mean", "lo": "psnr_ci_low", "hi": "psnr_ci_high",
        "ssim": "ssim_mean", "sec": "seconds_median", "J": "energy_dynamic_j_median",
        "J_iqr": "energy_dynamic_j_iqr", "n_E": "energy_runs", "vol": "volumes"}
NAMES = {"zero_filled_sc": "Zero-filled", "zero_filled_mc": "Zero-filled", "unet_sc": "U-Net",
         "varnet_mc": "E2E-VarNet", "dds_sc": "DDS", "dds_mc": "DDS"}
UNROLLED = {"multicoil": "varnet_mc", "singlecoil": "unet_sc"}


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path).rename(columns=LONG)
    for c in ("psnr_ci_low", "psnr_ci_high"):   # a missing CI may arrive as 0 or blank
        if c in d:
            d.loc[d[c] <= 0, c] = np.nan
    return d


def fmt(v, nd):
    return "--" if pd.isna(v) else f"{v:.{nd}f}"


def table_rows(d: pd.DataFrame, track: str) -> str:
    t = d[d.track == track]
    lines = []
    keys = t[["method", "steps", "precision"]].drop_duplicates()
    order = {"zero_filled_sc": 0, "zero_filled_mc": 0, "unet_sc": 1, "varnet_mc": 1, "dds_sc": 2, "dds_mc": 2}
    keys = keys.assign(o=keys.method.map(order), p=(keys.precision == "fp16").astype(int)).sort_values(["o", "p", "steps"])
    for _, k in keys.iterrows():
        cells = [NAMES[k.method], "--" if k.method.startswith("zero") else (str(int(k.steps)) if k.steps else "1"),
                 "--" if k.method.startswith("zero") else k.precision.upper().replace("FP", "FP")]
        for accel in (4, 8):
            r = t[(t.method == k.method) & (t.steps == k.steps) & (t.precision == k.precision) & (t.accel == accel)]
            if r.empty:
                cells += ["--"] * 4
                continue
            r = r.iloc[0]
            has_ci = "psnr_ci_low" in r and not pd.isna(r.psnr_ci_low)
            cells += [f"{r.psnr_mean:.2f} ({r.psnr_ci_low:.2f}--{r.psnr_ci_high:.2f})" if has_ci else fmt(r.psnr_mean, 2),
                      fmt(r.ssim_mean, 3), fmt(r.seconds_median, 3),
                      "--" if k.method.startswith("zero") else fmt(r.energy_dynamic_j_median, 1)]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def numbers(d: pd.DataFrame) -> str:
    out = []
    for track in ("multicoil", "singlecoil"):
        t = d[d.track == track]
        if t.empty:
            continue
        unr = UNROLLED[track]
        dds = "dds_mc" if track == "multicoil" else "dds_sc"
        for accel in (4, 8):
            a = t[t.accel == accel]
            zf = a[a.method.str.startswith("zero")].psnr_mean.max()
            u32 = a[(a.method == unr) & (a.precision == "fp32")]
            u16 = a[(a.method == unr) & (a.precision == "fp16")]
            dd = a[(a.method == dds) & (a.precision == "fp32")].sort_values("steps")
            if u32.empty or dd.empty:
                continue
            u32 = u32.iloc[0]
            best = dd.loc[dd.psnr_mean.idxmax()]
            out.append(f"[{track} R={accel}] zero-filled {zf:.2f} dB; {NAMES[unr]} FP32 {u32.psnr_mean:.2f} dB, "
                       f"{u32.energy_dynamic_j_median:.2f} J, {u32.seconds_median:.3f} s")
            out.append(f"  DDS best {best.psnr_mean:.2f} dB at {int(best.steps)} steps: {best.energy_dynamic_j_median:.1f} J, "
                       f"{best.seconds_median:.2f} s; energy ratio DDS-best/{NAMES[unr]} = "
                       f"{best.energy_dynamic_j_median / u32.energy_dynamic_j_median:.0f}x")
            for s0, s1 in ((10, 50), (50, 200), (200, 1000)):
                p0 = dd[dd.steps == s0].psnr_mean
                p1 = dd[dd.steps == s1].psnr_mean
                if len(p0) and len(p1):
                    out.append(f"  DDS PSNR gain {s0}->{s1} steps: {p1.iloc[0] - p0.iloc[0]:+.2f} dB")
            # smallest step count within 0.1 dB of the best
            near = dd[dd.psnr_mean >= best.psnr_mean - 0.1]
            out.append(f"  DDS within 0.1 dB of best from {int(near.steps.min())} steps")
            if not u16.empty:
                u16 = u16.iloc[0]
                out.append(f"  {NAMES[unr]} FP16/FP32: energy x{u16.energy_dynamic_j_median / u32.energy_dynamic_j_median:.2f}, "
                           f"time x{u16.seconds_median / u32.seconds_median:.2f}, PSNR {u16.psnr_mean - u32.psnr_mean:+.3f} dB")
            d16 = a[(a.method == dds) & (a.precision == "fp16") & (a.steps == 50)]
            d32 = dd[dd.steps == 50]
            if len(d16) and len(d32):
                out.append(f"  DDS-50 FP16/FP32: energy x{d16.energy_dynamic_j_median.iloc[0] / d32.energy_dynamic_j_median.iloc[0]:.2f}, "
                           f"PSNR {d16.psnr_mean.iloc[0] - d32.psnr_mean.iloc[0]:+.3f} dB")
            g = dd[(dd.energy_dynamic_j_median > 0)]
            if len(g) >= 3:
                slope = np.polyfit(np.log(g.steps), np.log(g.energy_dynamic_j_median), 1)[0]
                out.append(f"  DDS log-log slope energy vs steps: {slope:.3f}; J per step ~ "
                           f"{np.median(g.energy_dynamic_j_median / g.steps):.2f}")
    return "\n".join(out) + "\n"


def figures(d: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "font.family": "serif", "lines.markersize": 3.5})
    style = {("varnet_mc", "fp32"): ("tab:blue", "s"), ("varnet_mc", "fp16"): ("tab:cyan", "s"),
             ("unet_sc", "fp32"): ("tab:blue", "s"), ("unet_sc", "fp16"): ("tab:cyan", "s"),
             ("dds_mc", "fp32"): ("tab:red", "o"), ("dds_mc", "fp16"): ("tab:orange", "o"),
             ("dds_sc", "fp32"): ("tab:red", "o"), ("dds_sc", "fp16"): ("tab:orange", "o")}

    mc = d[d.track == "multicoil"]
    if not mc.empty:
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
        for ax, accel in zip(axes, (4, 8)):
            a = mc[(mc.accel == accel) & mc.energy_dynamic_j_median.notna() & (mc.energy_dynamic_j_median > 0)]
            for (m, p), g in a.groupby(["method", "precision"]):
                g = g.sort_values("steps")
                c, mk = style.get((m, p), ("k", "x"))
                yerr = None
                if "psnr_ci_low" in g:
                    lo = (g.psnr_mean - g.psnr_ci_low).clip(lower=0).fillna(0)
                    hi = (g.psnr_ci_high - g.psnr_mean).clip(lower=0).fillna(0)
                    yerr = [lo, hi]
                ax.errorbar(g.energy_dynamic_j_median, g.psnr_mean, yerr=yerr, color=c, marker=mk, capsize=1.5,
                            lw=0.8, label=f"{NAMES[m]} {p.upper()}")
                if m.startswith("dds") and p == "fp32":
                    for _, r in g.iterrows():
                        ax.annotate(str(int(r.steps)), (r.energy_dynamic_j_median, r.psnr_mean), fontsize=5,
                                    xytext=(2, -6), textcoords="offset points")
            zf = mc[(mc.accel == accel) & mc.method.str.startswith("zero")].psnr_mean.max()
            ax.axhline(zf, color="gray", ls=":", lw=0.8, label="Zero-filled")
            ax.set_xscale("log")
            ax.set_xlabel("GPU energy per slice (J, idle-subtracted)")
            ax.set_title(f"Multi-coil, R = {accel}", fontsize=7)
            ax.grid(alpha=0.3, lw=0.4)
        axes[0].set_ylabel("PSNR (dB)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.savefig(out / "fig_pareto_mc.pdf")
        plt.close(fig)

    dds = d[d.method.str.startswith("dds") & (d.precision == "fp32") & (d.energy_dynamic_j_median > 0)]
    if not dds.empty:
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
        for (track, accel), g in dds.groupby(["track", "accel"]):
            g = g.sort_values("steps")
            ax.plot(g.steps, g.energy_dynamic_j_median, marker="o", lw=0.8, label=f"{track}, R={accel}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("DDS steps (network evaluations per slice)")
        ax.set_ylabel("GPU energy per slice (J)")
        ax.grid(alpha=0.3, lw=0.4, which="both")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_energy_nfe.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(3.5, 2.2))
        for (track, accel), g in dds.groupby(["track", "accel"]):
            g = g.sort_values("steps")
            line, = ax.plot(g.steps, g.psnr_mean, marker="o", lw=0.8, label=f"DDS {track}, R={accel}")
            u = d[(d.track == track) & (d.accel == accel) & (d.method == UNROLLED[track]) & (d.precision == "fp32")]
            if len(u):
                ax.axhline(u.psnr_mean.iloc[0], color=line.get_color(), ls="--", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("DDS steps")
        ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.3, lw=0.4)
        ax.legend(frameon=False, fontsize=5)
        fig.tight_layout()
        fig.savefig(out / "fig_psnr_steps.pdf")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", type=Path)
    ap.add_argument("--out", type=Path, default=Path("paper_assets"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = load(args.summary)
    figures(d, args.out)
    for track, name in (("multicoil", "table_mc.tex"), ("singlecoil", "table_sc.tex")):
        if (d.track == track).any():
            (args.out / name).write_text(table_rows(d, track))
    (args.out / "numbers.txt").write_text(numbers(d))
    print((args.out / "numbers.txt").read_text())
    print("wrote", ", ".join(sorted(p.name for p in args.out.iterdir())))


if __name__ == "__main__":
    main()
