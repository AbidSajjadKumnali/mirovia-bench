"""Sweep runner: one process per GPU.

Builds the full job grid from the config, keeps the jobs assigned to this worker
(round-robin over the sorted grid, so slow and fast jobs spread evenly), and
writes one CSV row per measured run. Re-running the same command resumes: jobs
already written with status "ok" are skipped.

Run directly (one GPU):
    python -m mirovia_bench.runner --config configs/paper1_sc.yaml --worker 0 --num-workers 1
or through the launcher for all GPUs:
    python -m mirovia_bench.launch --config configs/paper1_sc.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mirovia_bench import data as D
from mirovia_bench import methods
from mirovia_bench.metrics import all_metrics

FIELDS = [
    "job_key", "status", "error", "track", "method", "accel", "center_fraction", "steps",
    "precision", "fname", "slice_idx", "rep", "seed", "nfe", "seconds", "region_iters", "energy_total_j",
    "energy_dynamic_j", "idle_power_w", "mean_power_w", "power_samples", "energy_source",
    "other_procs", "sm_mhz", "mem_mhz", "temp_c", "psnr", "ssim", "nmse", "prep_seconds",
    "gpu_nvml_index", "gpu_name", "worker", "timestamp",
]


@dataclass(frozen=True)
class Job:
    track: str
    method: str
    accel: int
    center_fraction: float
    steps: int
    precision: str
    slice_pos: int          # position in the track's slice list
    ref: D.SliceRef
    repeats: int

    @property
    def key(self) -> str:
        return (f"{self.track}|{self.method}|R{self.accel}|N{self.steps}|{self.precision}|"
                f"{self.ref.fname}|{self.ref.slice_idx}")


def load_config(path: str | Path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def build_jobs(cfg: dict) -> list[Job]:
    jobs: list[Job] = []
    for track, tcfg in cfg["tracks"].items():
        refs = D.load_slice_list(tcfg["slice_list"])
        for mname, mcfg in tcfg["methods"].items():
            n_slices = mcfg.get("max_slices", len(refs))
            # Either the full product steps x precisions, or an explicit list of
            # [steps, precision] pairs under "grid" (to run FP16 at a few step counts only).
            pairs = ([(int(s), p) for s, p in mcfg["grid"]] if "grid" in mcfg else
                     [(s, p) for s in mcfg.get("steps", [0]) for p in mcfg.get("precisions", ["fp32"])])
            reps_subset = mcfg.get("repeats", cfg["repeats"])
            for accel, cf in tcfg["accelerations"]:
                for steps, precision in pairs:
                    for pos, ref in enumerate(refs[:n_slices]):
                        reps = reps_subset if pos < cfg["energy_subset"] else 1
                        jobs.append(Job(track, mname, int(accel), float(cf), int(steps),
                                        precision, pos, ref, reps))
    jobs.sort(key=lambda j: (j.method, j.steps, j.accel, j.precision, j.slice_pos))
    return jobs


def shard(jobs: list[Job], worker: int, num_workers: int) -> list[Job]:
    return [j for i, j in enumerate(jobs) if i % num_workers == worker]


def done_keys(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with csv_path.open() as f:
        return {(r["job_key"], r["rep"]) for r in csv.DictReader(f) if r["status"] == "ok"}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


class _NullMeter:
    """Used for CPU-only methods: times the run, reports no GPU energy."""

    idle_power_w = float("nan")

    def region(self):
        meter = self

        class _R:
            def __enter__(self):
                self.t0 = time.perf_counter()
                return self

            def __exit__(self, *exc):
                from mirovia_bench.energy import Measurement

                self.result = Measurement(time.perf_counter() - self.t0, float("nan"),
                                          float("nan"), float("nan"), 0, meter.idle_power_w, 0,
                                          "none", {})
                return False

        return _R()


def run_worker(cfg: dict, worker: int, num_workers: int, out_dir: Path,
               meter_factory=None, device: str = "cuda:0", slice_loader=D.load_slice) -> Path:
    """Run this worker's share of the grid. `meter_factory` and `slice_loader` are injectable for tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"worker{worker}.csv"
    if csv_path.exists():
        with csv_path.open() as f:
            header = f.readline().strip().split(",")
        if header != FIELDS:   # written by an older version: keep it aside, start a new file
            old = csv_path.with_name(f"worker{worker}.old-{int(time.time())}.csv.bak")
            csv_path.rename(old)
            print(f"note: {csv_path.name} had an older column layout; moved to {old.name}")
    done = done_keys(csv_path)
    jobs = shard(build_jobs(cfg), worker, num_workers)
    nvml_index = int(os.environ.get("MIROVIA_NVML_INDEX", "-1"))

    meter, gpu_name = None, "none"
    if meter_factory is not None:
        meter, gpu_name = meter_factory()

    manifest = {
        "worker": worker, "num_workers": num_workers, "jobs": len(jobs), "git_commit": _git_commit(),
        "host": platform.node(), "python": platform.python_version(), "nvml_index": nvml_index,
        "gpu_name": gpu_name, "config": cfg, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        manifest.update(torch=torch.__version__, cuda=torch.version.cuda,
                        cudnn=torch.backends.cudnn.version())
    except Exception:  # noqa: BLE001
        pass

    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        loaded: dict[str, object] = {}
        warmed: set[tuple] = set()
        idle_measured = False
        for job in jobs:
            reps_todo = [r for r in range(job.repeats) if (job.key, str(r)) not in done]
            if not reps_todo:
                continue
            base = dict(job_key=job.key, track=job.track, method=job.method, accel=job.accel,
                        center_fraction=job.center_fraction, steps=job.steps,
                        precision=job.precision, fname=job.ref.fname, slice_idx=job.ref.slice_idx,
                        gpu_nvml_index=nvml_index, gpu_name=gpu_name, worker=worker)
            try:
                mcfg = cfg["tracks"][job.track]["methods"][job.method]
                # "base" lets one config run a registered method under another name (e.g. a seed
                # variant); variants of the same base share one loaded model.
                base_name = mcfg.get("base", job.method)
                if base_name not in loaded:
                    loaded[base_name] = methods.build(base_name, mcfg.get("options", {})).load(device)
                method = loaded[base_name]
                this_meter = meter if (method.uses_gpu and meter is not None) else _NullMeter()
                if method.uses_gpu and meter is not None and not idle_measured:
                    meter.measure_idle(cfg["idle_seconds"])
                    idle_measured = True

                sd = slice_loader(job.ref)
                t_prep = time.perf_counter()
                prep = method.prepare(sd, job.accel, job.center_fraction)
                prep_seconds = time.perf_counter() - t_prep

                warm_key = (job.method, job.precision, job.accel)
                if method.uses_gpu and warm_key not in warmed:
                    for _ in range(cfg["warmup_runs"]):
                        method.run(prep, min(job.steps, cfg["warmup_steps"]) or job.steps,
                                   job.precision, seed=12345)
                    warmed.add(warm_key)

                for rep in reps_todo:
                    seed = cfg["seed"] + 100000 * int(mcfg.get("seed_offset", 0)) + 1000 * rep + job.slice_pos
                    # Short GPU runs are repeated inside one measured window until it lasts
                    # min_region_seconds (Yang et al., SC'24: NVML power is updated every
                    # 20 ms with a 10 ms window on Volta); time and energy are per run.
                    min_s = float(cfg.get("min_region_seconds", 0.0)) if method.uses_gpu else 0.0
                    iters = 0
                    with this_meter.region() as region:
                        t_start = time.perf_counter()
                        while True:
                            out = method.run(prep, job.steps, job.precision, seed)
                            if iters == 0:
                                recon, nfe = out
                            iters += 1
                            if time.perf_counter() - t_start >= min_s:
                                break
                    m = region.result
                    q = all_metrics(sd.target, recon, sd.maxval)
                    writer.writerow({**base, "status": "ok", "error": "", "rep": rep, "seed": seed,
                                     "nfe": nfe, "seconds": m.seconds / iters, "region_iters": iters,
                                     "energy_total_j": m.energy_total_j / iters,
                                     "energy_dynamic_j": m.energy_dynamic_j / iters,
                                     "idle_power_w": m.idle_power_w, "mean_power_w": m.mean_power_w,
                                     "power_samples": m.power_samples, "energy_source": m.source,
                                     "other_procs": m.other_procs,
                                     "sm_mhz": m.clocks.get("sm_mhz", ""),
                                     "mem_mhz": m.clocks.get("mem_mhz", ""),
                                     "temp_c": m.clocks.get("temp_c", ""), **q,
                                     "prep_seconds": prep_seconds,
                                     "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})
                    fh.flush()
                    if job.slice_pos < cfg.get("save_recon_slices", 0) and rep == 0:
                        rdir = out_dir / "recon"
                        rdir.mkdir(exist_ok=True)
                        np.save(rdir / (job.key.replace("|", "__") + ".npy"), recon)
            except Exception as exc:  # noqa: BLE001 - record and keep going
                writer.writerow({**base, "status": "error", "rep": -1,
                                 "error": f"{type(exc).__name__}: {exc}"[:500],
                                 "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})
                fh.flush()
                (out_dir / f"worker{worker}.errors.log").open("a").write(
                    f"--- {job.key}\n{traceback.format_exc()}\n")
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass

    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out_dir / f"manifest_worker{worker}.json").write_text(json.dumps(manifest, indent=1, default=str))
    return csv_path


def _nvml_meter_factory():
    import torch

    from mirovia_bench.energy import EnergyMeter, NvmlBackend

    index = int(os.environ["MIROVIA_NVML_INDEX"])
    backend = NvmlBackend(index)
    return EnergyMeter(backend, sync=torch.cuda.synchronize), backend.name()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="results folder (default: results/<run_name>)")
    ap.add_argument("--no-energy", action="store_true", help="skip NVML (quality-only runs)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out or Path("results") / cfg["run_name"])
    if "MIROVIA_NVML_INDEX" not in os.environ and not args.no_energy:
        raise SystemExit("MIROVIA_NVML_INDEX not set: start through mirovia_bench.launch, "
                         "or set it to the GPU's nvidia-smi index, or pass --no-energy")
    factory = None if args.no_energy else _nvml_meter_factory
    path = run_worker(cfg, args.worker, args.num_workers, out, meter_factory=factory)
    print(f"worker {args.worker} finished -> {path}")


if __name__ == "__main__":
    main()
