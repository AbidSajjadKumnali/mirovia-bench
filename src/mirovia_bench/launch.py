"""Run the sweep on several GPUs at once: one worker process per GPU.

Why one process per GPU (and not one job across GPUs): each run's energy is read
from its own GPU's counter, so a slice must run start-to-finish on one card.
Parallelism comes from giving different jobs to different GPUs.

GPU selection (all on by default, all overridable):
* GPUs driving a display are skipped (their idle power and contention differ);
  use --include-display to keep them.
* GPUs already running someone else's job are skipped, because shared GPUs make
  energy numbers meaningless; use --allow-busy for quality-only runs.
* --gpus 1,2,3 picks GPUs by their nvidia-smi index and skips the checks.

Example (inside tmux):
    python -m mirovia_bench.launch --config configs/paper1.yaml --ntfy my-private-topic
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def discover_gpus(include_display: bool, allow_busy: bool) -> tuple[list[int], list[str]]:
    import pynvml

    pynvml.nvmlInit()
    chosen, notes = [], []
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        name = pynvml.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        try:
            display = bool(pynvml.nvmlDeviceGetDisplayActive(h))
        except pynvml.NVMLError:
            display = False
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
        if display and not include_display:
            notes.append(f"GPU {i} ({name}): skipped, drives a display")
        elif procs and not allow_busy:
            notes.append(f"GPU {i} ({name}): skipped, {len(procs)} other process(es) running")
        else:
            chosen.append(i)
            notes.append(f"GPU {i} ({name}): used")
    return chosen, notes


def notify(topic: str | None, message: str) -> None:
    if not topic:
        return
    try:
        urllib.request.urlopen(urllib.request.Request(
            f"https://ntfy.sh/{topic}", data=message.encode(), method="POST"), timeout=10)
    except Exception as exc:  # noqa: BLE001 - a failed notification must not stop the run
        print(f"(notification failed: {exc})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", default=None, help="comma-separated nvidia-smi indices, e.g. 1,2,3")
    ap.add_argument("--include-display", action="store_true")
    ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--no-energy", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ntfy", default=None, help="ntfy.sh topic for a phone alert when done")
    args = ap.parse_args()

    if args.gpus:
        gpus = [int(g) for g in args.gpus.split(",")]
        print(f"using GPUs {gpus} as given")
    else:
        gpus, notes = discover_gpus(args.include_display, args.allow_busy)
        print("\n".join(notes))
    if not gpus:
        sys.exit("no usable GPU: free one, or pass --gpus / --allow-busy")

    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out or Path("results") / cfg["run_name"])
    out.mkdir(parents=True, exist_ok=True)

    procs = []
    for w, gpu in enumerate(gpus):
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
               "MIROVIA_NVML_INDEX": str(gpu)}
        cmd = [sys.executable, "-m", "mirovia_bench.runner", "--config", args.config,
               "--worker", str(w), "--num-workers", str(len(gpus)), "--out", str(out)]
        if args.no_energy:
            cmd.append("--no-energy")
        log = (out / f"worker{w}.log").open("a")
        procs.append((w, gpu, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)))
        print(f"worker {w} -> GPU {gpu}, log {out / f'worker{w}.log'}")

    notify(args.ntfy, f"MIROVIA run {cfg['run_name']} started on GPUs {gpus}")
    t0 = time.time()
    failed = []
    for w, gpu, p in procs:
        if p.wait() != 0:
            failed.append(f"worker {w} (GPU {gpu}) exit {p.returncode}")
    hours = (time.time() - t0) / 3600
    msg = (f"MIROVIA run {cfg['run_name']} finished in {hours:.2f} h. "
           + ("All workers OK." if not failed else "FAILED: " + "; ".join(failed)))
    print(msg)
    notify(args.ntfy, msg)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
