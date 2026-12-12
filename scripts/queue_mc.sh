#!/usr/bin/env bash
# Queue the multi-coil track so it runs unattended after the single-coil run.
#   bash scripts/queue_mc.sh            (inside tmux, from the repo folder)
#
# 1. waits for the multi-coil download and the background unpacking to finish
# 2. checks the archive against NYU's SHA256 list
# 3. chooses and checks the multi-coil slices
# 4. waits until the single-coil run has finished (shared GPUs spoil energy readings)
# 5. smoke test with a quality gate: VarNet and DDS must beat zero-filled by >= 1 dB
# 6. starts the full multi-coil run
# Stops with a message at the first step that fails.
set -uo pipefail
F=${FASTMRI_DIR:-/raid/abid-dataset/fastmri}
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${MIROVIA_ENV:-/raid/abid-dataset/envs/mirovia}/bin/activate"
log() { echo "$(date +%H:%M:%S) $*"; }

while pgrep -f "curl.*knee_multicoil_val" >/dev/null; do
  log "downloading multi-coil: $(du -h "$F/knee_multicoil_val.tar.xz" | cut -f1) of 93.8G, unpacked $(ls "$F/multicoil_val" 2>/dev/null | wc -l)"
  sleep 300
done
n=-1
until [ "$n" = "$(ls "$F/multicoil_val" | wc -l)" ]; do n=$(ls "$F/multicoil_val" | wc -l); sleep 60; done
log "unpacked: $n multi-coil files"

want=$(grep -i "knee_multicoil_val.tar.xz" "$F/SHA256" | awk '{print $1}')
got=$(sha256sum "$F/knee_multicoil_val.tar.xz" | awk '{print $1}')
if [ -z "$want" ] || [ "$want" != "$got" ]; then
  log "CHECKSUM MISMATCH (want $want, got $got): stopping. Re-run the download (curl -C - resumes)."; exit 1
fi
log "checksum OK"

python scripts/prepare_slices.py --multicoil "$F/multicoil_val" || { log "slice preparation failed: stopping"; exit 1; }

while pgrep -f "mirovia_bench.launch --config configs/paper1_sc.yaml" >/dev/null; do
  log "waiting for the single-coil run: $(cat results/paper1_sc/worker*.csv 2>/dev/null | grep -c ',ok,') runs done"
  sleep 300
done
log "single-coil run finished"

python -m mirovia_bench.launch --config configs/smoke_mc.yaml || { log "smoke run failed: stopping"; exit 1; }
python -m mirovia_bench.analyze results/smoke_mc > /dev/null
python - <<'PY' || { echo "quality gate FAILED: full multi-coil run not started"; exit 1; }
import pandas as pd
d = pd.read_csv("results/smoke_mc/summary.csv")
rows = pd.concat([pd.read_csv(f) for f in __import__("glob").glob("results/smoke_mc/worker*.csv")])
print(d[["method", "steps", "precision", "psnr_mean", "ssim_mean", "seconds_median", "energy_dynamic_j_median"]].round(3).to_string(index=False))
zf = d[d.method == "zero_filled_mc"].psnr_mean.max()
vn = d[d.method == "varnet_mc"].psnr_mean.max()
dd = d[(d.method == "dds_mc") & (d.precision == "fp32")].psnr_mean.max()
errors = int((rows.status == "error").sum())
print(f"gate: errors={errors}  zero-filled {zf:.2f}  VarNet {vn:.2f}  DDS {dd:.2f} dB")
assert errors == 0 and vn >= zf + 1 and dd >= zf + 1
print("quality gate passed")
PY
log "starting the full multi-coil run"
python -m mirovia_bench.launch --config configs/paper1_mc.yaml
log "multi-coil run finished"
python -m mirovia_bench.analyze results/paper1_sc results/paper1_mc --out results/paper1
log "all done: results/paper1/report.md"
