"""Send run status and the results tables to a phone via ntfy.sh.

    python scripts/notify_results.py --topic <private-topic>

Watches queue_mc.log. Sends:
* the single-coil summary table when the single-coil run has finished,
* the combined summary, energy fit and run counts when everything is done,
* the last log lines if a step stops (checksum, slices, quality gate, ...).

Only aggregate numbers are sent (no data, no images). Messages are split to
stay under ntfy's 4 KB message limit. --dry-run prints instead of sending.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

COLS = ["track", "method", "accel", "steps", "precision", "volumes", "psnr_mean", "psnr_ci_low",
        "psnr_ci_high", "ssim_mean", "seconds_median", "energy_dynamic_j_median",
        "energy_dynamic_j_iqr", "energy_runs"]
SHORT = {"psnr_mean": "psnr", "psnr_ci_low": "lo", "psnr_ci_high": "hi", "ssim_mean": "ssim",
         "seconds_median": "sec", "energy_dynamic_j_median": "J", "energy_dynamic_j_iqr": "J_iqr",
         "energy_runs": "n_E", "volumes": "vol", "precision": "prec"}


def send(topic: str, title: str, body: str, dry: bool) -> None:
    if dry:
        print(f"--- [{title}] ({len(body.encode())} bytes)\n{body}")
        return
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=body.encode(), method="POST",
                                 headers={"Title": title})
    for attempt in range(3):
        try:
            urllib.request.urlopen(req, timeout=20)
            break
        except Exception as exc:  # noqa: BLE001 - keep trying, never crash the watcher
            print(f"(send failed: {exc})")
            time.sleep(10)
    time.sleep(3)   # stay well inside ntfy's rate limit


def chunks(lines: list[str], limit: int = 3500) -> list[str]:
    out, cur = [], ""
    header = lines[0]
    for line in lines[1:]:
        if len((cur or header) + "\n" + line) > limit:
            out.append(cur)
            cur = header
        cur = (cur or header) + "\n" + line
    if cur:
        out.append(cur)
    return out


def table_text(summary_csv: Path) -> list[str]:
    import pandas as pd

    d = pd.read_csv(summary_csv)
    d = d[[c for c in COLS if c in d.columns]].rename(columns=SHORT)
    for c in ("psnr", "lo", "hi"):
        d[c] = d[c].round(2)
    d["ssim"] = d["ssim"].round(4)
    d["sec"] = d["sec"].round(3)
    d["J"] = d["J"].round(2)
    d["J_iqr"] = d["J_iqr"].round(2)
    return d.to_csv(index=False).strip().splitlines()


def send_table(topic: str, title: str, csv_path: Path, dry: bool) -> None:
    parts = chunks(table_text(csv_path))
    for i, part in enumerate(parts, 1):
        send(topic, f"{title} ({i}/{len(parts)})", part, dry)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--log", default="queue_mc.log")
    ap.add_argument("--poll", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    log = Path(args.log)
    send(args.topic, "MIROVIA watcher started", "You will get the results tables here.", args.dry_run)

    sc_sent = False
    while True:
        text = log.read_text() if log.exists() else ""
        if not sc_sent and "single-coil run finished" in text:
            subprocess.run([sys.executable, "-m", "mirovia_bench.analyze", "results/paper1_sc"],
                           capture_output=True)
            if Path("results/paper1_sc/summary.csv").exists():
                send_table(args.topic, "MIROVIA single-coil results", Path("results/paper1_sc/summary.csv"),
                           args.dry_run)
            sc_sent = True
        if "all done" in text:
            out = Path("results/paper1")
            report = (out / "report.md").read_text().splitlines()
            send(args.topic, "MIROVIA ALL DONE: run counts", "\n".join(report[:5]), args.dry_run)
            send_table(args.topic, "MIROVIA final results", out / "summary.csv", args.dry_run)
            if (out / "energy_fit.csv").exists():
                send(args.topic, "MIROVIA energy vs steps fit",
                     (out / "energy_fit.csv").read_text().strip(), args.dry_run)
            return
        if any(k in text for k in ("FAILED", "MISMATCH", "stopping")):
            send(args.topic, "MIROVIA STOPPED", "\n".join(text.strip().splitlines()[-20:])[-3500:],
                 args.dry_run)
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
