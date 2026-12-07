# mirovia-bench

Energy, latency and image quality of MRI reconstruction methods, measured on
the same data, masks and GPU. Code for Paper 1:

> **Joules per Slice: An Energy–Accuracy–Latency Benchmark of Diffusion and
> Unrolled Networks for Accelerated MRI Reconstruction** (target: IEEE CONECCT 2027)

## Status

| Part | State |
|---|---|
| Energy meter, metrics, data checks, runner, launcher, analysis | Implemented; 17 unit tests pass on CPU with a simulated GPU |
| U-Net, VarNet, Score-MRI adapters | Implemented against the official code; **not yet run on a GPU** (first run: Friday smoke test) |

## What is compared

| Track | Data | Methods |
|---|---|---|
| Single-coil | fastMRI knee single-coil validation, target `reconstruction_esc` | Zero-filled · fastMRI U-Net (pretrained) · Score-MRI, 25–1000 steps |
| Multi-coil | fastMRI knee multi-coil validation (15 coils), target `reconstruction_rss` | Zero-filled · fastMRI E2E-VarNet (pretrained) · Score-MRI hybrid, 25–100 steps |

Masks: fastMRI `RandomMaskFunc`, R = 4 (centre 8%) and R = 8 (centre 4%), seeded
by file name, applied on each method's own k-space grid. Metrics follow fastMRI
(PSNR/SSIM with the volume maximum as data range). Confidence intervals resample
volumes, not slices.

Network passes per Score-MRI step are counted with a hook: 4 for single-coil
(Algorithm 3) and 60 for the multi-coil hybrid sampler (Algorithm 5, which loops
over all 15 coils). That difference is one of the paper's findings.

**Documented deviations from the Score-MRI demo scripts** (the samplers
themselves are unchanged): images are scaled by their own maximum magnitude
with phase untouched, and coil maps come from ESPIRiT on the *undersampled*
k-space centre instead of fully sampled data.

## Energy protocol

* NVML cumulative energy counter read before and after each run, after
  `torch.cuda.synchronize()`; 10 Hz power trace kept as a cross-check and fallback.
* Idle power measured per GPU worker (30 s); reported energy is idle-subtracted
  ("dynamic"), total energy is kept too.
* One warm-up run per (method, precision, R); 3 repeats on the first 10 slices.
* Runs with another process on the same GPU are flagged and left out of energy
  statistics.
* Only GPU energy is measured (not CPU, memory or cooling); coil-map estimation
  runs on the CPU and is timed separately (`prep_seconds`).

## Using several GPUs

`mirovia_bench.launch` starts one worker per GPU and splits the jobs between
them. A run never spans two GPUs, because its energy is read from one card's
counter. By default the launcher skips GPUs that drive a display or already run
someone else's job (both would distort energy); override with
`--include-display`, `--allow-busy` or an explicit `--gpus 0,1,2,3`.

---

## Runbook

### Once: setup (Wednesday or Thursday, ~30 min)

```bash
cd /raid/abid-dataset
git clone https://github.com/AbidSajjadKumnali/mirovia-bench.git
cd mirovia-bench
bash scripts/setup_dgx.sh          # venv, packages, Score-MRI code, weights, CUDA ops, tests
```

Every new terminal afterwards:

```bash
source /raid/abid-dataset/envs/mirovia/bin/activate
cd /raid/abid-dataset/mirovia-bench
export SCORE_MRI_DIR=$PWD/third_party/score-MRI MIROVIA_WEIGHTS=$PWD/weights
```

### Once: choose and check the slices (after the downloads are unpacked)

```bash
ls /raid/abid-dataset/fastmri      # note the two folder names the archives created
python scripts/prepare_slices.py \
  --singlecoil /raid/abid-dataset/fastmri/singlecoil_val \
  --multicoil  /raid/abid-dataset/fastmri/multicoil_val
```

Expected: `80 slices from 10 volumes` for each track and a worst target
mismatch below `1e-2`. If it stops with "target mismatch", stop and report it.

### Friday: smoke test (~15–30 min)

```bash
tmux new -s smoke
python -m mirovia_bench.launch --config configs/smoke.yaml
python -m mirovia_bench.analyze results/smoke
cat results/smoke/report.md
python scripts/estimate_budget.py --smoke results/smoke --config configs/paper1.yaml --gpus 4
```

Check: no errors in `report.md`, PSNR of U-Net/VarNet well above zero-filled,
energy source `counter`. The last command prints the full run's GPU-hours from
measured speed. If it is more than ~10 h on your GPUs, cut `max_slices` or the
1000-step entries in `configs/paper1.yaml` before Saturday.

### Saturday: full run

```bash
tmux new -s paper1
python -m mirovia_bench.launch --config configs/paper1.yaml --ntfy <your-private-topic>
# detach: Ctrl+b d    re-attach: tmux attach -t paper1
# progress: wc -l results/paper1/worker*.csv ; tail results/paper1/worker0.log
```

If anything stops, run the same command again: finished runs are skipped.

### Sunday: results

```bash
python -m mirovia_bench.analyze results/paper1
```

Gives `summary.csv`, `energy_fit.csv`, `pareto_<track>_R<R>.png`,
`energy_vs_nfe.png` and `report.md` for the paper.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `nvcc not found` in setup | Score-MRI compiles two CUDA ops. Load a CUDA toolkit matching `torch.version.cuda`. |
| `no energy counter` for a GPU | Energy falls back to integrating the power trace; noted in `energy_source`. |
| Error rows with `fp16` for Score-MRI | Its custom ops may not support half precision; report FP16 for U-Net/VarNet only. |
| `CUDA out of memory` rows | Another job is using the GPU; free it or pick GPUs with `--gpus`. |
| PSNR of a method near zero-filled | Wrong weights or normalisation: check the smoke run's saved images in `results/smoke/recon/`. |

## Licences and data

Code: MIT. Score-MRI (third_party, Apache-2.0) and fastMRI (MIT) are downloaded,
not copied. fastMRI data are used under the NYU data-sharing agreement and are
never committed (see `.gitignore`); ask NYU before publishing images from the dataset.
