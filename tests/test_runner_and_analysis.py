"""End-to-end test of the runner and analysis with a fake method, fake data and a fake GPU."""
import csv

import numpy as np
import pandas as pd

from mirovia_bench import analyze, methods
from mirovia_bench import data as D
from mirovia_bench.energy import EnergyMeter
from mirovia_bench.runner import build_jobs, run_worker, shard
from tests.test_energy import FakeBackend


class FakeMethod:
    """'Reconstruction' improves with steps; one fake network pass per step."""

    uses_gpu = True
    calls = 0

    def load(self, device):
        return self

    def prepare(self, sd, accel, cf):
        return sd.target

    def run(self, prep, steps, precision, seed):
        FakeMethod.calls += 1
        noise = np.random.default_rng(seed).standard_normal(prep.shape) * (1.0 / max(steps, 1))
        return (prep + noise).astype(np.float32), steps


class BrokenMethod(FakeMethod):
    def run(self, prep, steps, precision, seed):
        raise RuntimeError("CUDA out of memory (simulated)")


def _setup(tmp_path, monkeypatch):
    monkeypatch.setitem(methods.REGISTRY, "fake", ("tests.test_runner_and_analysis", "FakeMethod", {}))
    monkeypatch.setitem(methods.REGISTRY, "broken", ("tests.test_runner_and_analysis", "BrokenMethod", {}))
    refs = [D.SliceRef("singlecoil", f"/d/file{v}.h5", f"file{v}.h5", s) for v in range(3) for s in (10, 11)]
    D.save_slice_list(refs, tmp_path / "slices.json")
    cfg = {
        "run_name": "t", "seed": 1, "repeats": 3, "energy_subset": 2, "idle_seconds": 0.05,
        "warmup_runs": 1, "warmup_steps": 2, "save_recon_slices": 1,
        "tracks": {"singlecoil": {
            "slice_list": str(tmp_path / "slices.json"),
            "accelerations": [[4, 0.08]],
            "methods": {"fake": {"steps": [5, 50], "precisions": ["fp32"]},
                        "broken": {"max_slices": 1}},
        }},
    }
    rng = np.random.default_rng(0)

    def loader(ref):
        t = rng.random((320, 320)).astype(np.float32)
        return D.SliceData(ref, np.zeros((640, 368), np.complex64), t, float(t.max()), {})

    def meter_factory():
        return EnergyMeter(FakeBackend(watts=150, idle_watts=40), sample_period_s=0.005), "FakeGPU"

    return cfg, loader, meter_factory


def test_grid_and_sharding_cover_every_job_once(tmp_path, monkeypatch):
    cfg, _, _ = _setup(tmp_path, monkeypatch)
    jobs = build_jobs(cfg)
    assert len(jobs) == 2 * 6 + 1  # fake: 2 step counts x 6 slices; broken: 1 slice
    shards = [shard(jobs, w, 3) for w in range(3)]
    keys = [j.key for s in shards for j in s]
    assert sorted(keys) == sorted(j.key for j in jobs)
    assert [j.repeats for j in jobs if j.method == "fake" and j.steps == 5] == [3, 3, 1, 1, 1, 1]


def test_runner_writes_rows_records_errors_and_resumes(tmp_path, monkeypatch):
    cfg, loader, meter_factory = _setup(tmp_path, monkeypatch)
    out = tmp_path / "res"
    run_worker(cfg, 0, 1, out, meter_factory=meter_factory, slice_loader=loader)
    rows = list(csv.DictReader((out / "worker0.csv").open()))
    ok = [r for r in rows if r["status"] == "ok"]
    err = [r for r in rows if r["status"] == "error"]
    assert len(ok) == 2 * (2 * 3 + 4 * 1)          # 2 step counts x (2 slices x 3 reps + 4 slices x 1)
    assert len(err) == 1 and "out of memory" in err[0]["error"]
    assert all(float(r["energy_total_j"]) > 0 for r in ok)
    assert all(r["energy_source"] == "counter" for r in ok)
    assert (out / "manifest_worker0.json").exists()
    assert len(list((out / "recon").glob("*.npy"))) == 2   # first slice, both step counts

    calls_before = FakeMethod.calls
    run_worker(cfg, 0, 1, out, meter_factory=meter_factory, slice_loader=loader)
    rows2 = list(csv.DictReader((out / "worker0.csv").open()))
    assert len([r for r in rows2 if r["status"] == "ok"]) == len(ok)   # nothing re-run
    assert FakeMethod.calls == calls_before                             # not even warm-ups


def test_analysis_produces_summary_figures_and_report(tmp_path, monkeypatch):
    cfg, loader, meter_factory = _setup(tmp_path, monkeypatch)
    out = tmp_path / "res"
    run_worker(cfg, 0, 1, out, meter_factory=meter_factory, slice_loader=loader)
    analyze.main([str(out)])
    summary = pd.read_csv(out / "summary.csv")
    fake = summary[summary["method"] == "fake"].set_index("steps")
    assert fake.loc[50, "psnr_mean"] > fake.loc[5, "psnr_mean"]          # more steps, better image
    assert fake.loc[5, "volumes"] == 3
    assert fake.loc[5, "psnr_ci_low"] <= fake.loc[5, "psnr_mean"] <= fake.loc[5, "psnr_ci_high"]
    assert (out / "pareto_singlecoil_R4.png").exists()
    assert "errors: 1" in (out / "report.md").read_text()


def test_pareto_front():
    pts = pd.DataFrame({"energy_dynamic_j_median": [1, 2, 3, 4], "psnr_mean": [30, 29, 33, 32]})
    front = analyze.pareto_front(pts)
    assert front["psnr_mean"].tolist() == [30, 33]


def test_bootstrap_ci_contains_mean():
    v = np.array([30.0, 31.0, 32.0, 33.0, 34.0])
    lo, hi = analyze.bootstrap_ci(v)
    assert lo < v.mean() < hi


def test_short_gpu_runs_are_repeated_inside_one_window(tmp_path, monkeypatch):
    cfg, loader, meter_factory = _setup(tmp_path, monkeypatch)
    cfg["min_region_seconds"] = 0.05
    cfg["tracks"]["singlecoil"]["methods"] = {"fake": {"steps": [5], "max_slices": 1}}
    cfg["repeats"] = 1
    out = tmp_path / "rep"
    run_worker(cfg, 0, 1, out, meter_factory=meter_factory, slice_loader=loader)
    rows = [r for r in csv.DictReader((out / "worker0.csv").open()) if r["status"] == "ok"]
    assert len(rows) == 1
    r = rows[0]
    assert int(r["region_iters"]) > 1                          # the fake run is far shorter than 50 ms
    assert float(r["seconds"]) * int(r["region_iters"]) >= 0.05 * 0.9
    assert float(r["energy_total_j"]) > 0


def test_old_csv_layout_is_set_aside(tmp_path, monkeypatch):
    cfg, loader, meter_factory = _setup(tmp_path, monkeypatch)
    out = tmp_path / "old"
    out.mkdir()
    (out / "worker0.csv").write_text("job_key,status,rep\nx,ok,0\n")
    run_worker(cfg, 0, 1, out, meter_factory=meter_factory, slice_loader=loader)
    assert list(out.glob("worker0.old-*.csv.bak"))
    assert open(out / "worker0.csv").readline().startswith("job_key,status,error")


def test_seed_variants_share_a_model_and_differ_in_seed(tmp_path, monkeypatch):
    cfg, loader, meter_factory = _setup(tmp_path, monkeypatch)
    cfg["save_recon_slices"] = 10
    cfg["tracks"]["singlecoil"]["methods"] = {
        "fake": {"grid": [[50, "fp16"]]},
        "fake_seed1": {"base": "fake", "seed_offset": 1, "grid": [[50, "fp16"]]},
    }
    run_worker(cfg, 0, 1, tmp_path / "out", meter_factory=meter_factory, device="cpu", slice_loader=loader)
    rows = list(csv.DictReader(open(tmp_path / "out" / "worker0.csv")))
    assert all(r["status"] == "ok" for r in rows)
    by = {}
    for r in rows:
        if r["rep"] == "0":
            by.setdefault((r["fname"], r["slice_idx"]), {})[r["method"]] = int(r["seed"])
    assert by and all(v["fake_seed1"] - v["fake"] == 100000 for v in by.values())
    saved = list((tmp_path / "out" / "recon").glob("*.npy"))
    assert len([f for f in saved if "fake_seed1" in f.name]) == 6   # every slice saved for the variant
