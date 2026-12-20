#!/usr/bin/env bash
# Remaining DGX checks for Paper 1; text results go to the phone, images stay on the DGX.
#   bash scripts/dgx_pending.sh <ntfy-topic>        (inside tmux)
#   STEPS=3 bash scripts/dgx_pending.sh <ntfy-topic>   runs only the listed steps (e.g. STEPS=34)
#  1. GPU power limits (for the "300 W" sentence)
#  2. energy per network evaluation per GPU (sc 33 J vs mc 30 J per step)
#  3. U-Net cross-check against fastMRI's own pipeline (needs one GPU with >= 8 GB free, ~5 min)
#  4. example-reconstruction figures -> results/paper1/fig_recon_{mc,sc}.pdf (copy with WinSCP)
set -uo pipefail
TOPIC=${1:?usage: dgx_pending.sh <ntfy-topic>}
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${MIROVIA_ENV:-/raid/abid-dataset/envs/mirovia}/bin/activate"
OUT=results/paper1/pending; mkdir -p "$OUT"
send() { curl -s -H "Title: $1" --data-binary @"$2" "ntfy.sh/$TOPIC" >/dev/null || true; }
log() { echo "$(date +%H:%M:%S) $*"; }
STEPS=${STEPS:-1234}
want() { [[ $STEPS == *$1* ]]; }

if want 1; then
log "1/4 power limits"
nvidia-smi --query-gpu=index,name,power.limit,power.default_limit,power.max_limit --format=csv > "$OUT/power.csv"
cat "$OUT/power.csv"; send "MIROVIA power limits" "$OUT/power.csv"

fi
if want 2; then
log "2/4 energy per GPU"
python scripts/per_gpu.py results/paper1_sc results/paper1_mc > "$OUT/per_gpu.txt" 2>&1
cat "$OUT/per_gpu.txt"; send "MIROVIA energy per GPU" "$OUT/per_gpu.txt"

fi
if want 3; then
log "3/4 U-Net cross-check"
GPU=$(python - <<'PY'
import pynvml
pynvml.nvmlInit()
best = max(range(pynvml.nvmlDeviceGetCount()),
           key=lambda i: pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).free)
free_gb = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(best)).free / 2**30
print(best if free_gb >= 8 else "")
PY
)
if [ -n "$GPU" ]; then
  log "using GPU $GPU"
  CUDA_VISIBLE_DEVICES=$GPU python scripts/check_unet_official.py --slices data/slices_singlecoil.json \
    > "$OUT/unet_check.csv" 2> "$OUT/unet_check.err" || tail -5 "$OUT/unet_check.err" >> "$OUT/unet_check.csv"
else
  echo "skipped: no GPU with 8 GB free - run again later" > "$OUT/unet_check.csv"
fi
cat "$OUT/unet_check.csv"; send "MIROVIA U-Net cross-check" "$OUT/unet_check.csv"

fi
if want 4; then
log "4/4 reconstruction figures (stay on the DGX)"
{ python scripts/recon_figure.py --track multicoil --results results/paper1_mc --out results/paper1/fig_recon_mc.pdf
  python scripts/recon_figure.py --track singlecoil --results results/paper1_sc --out results/paper1/fig_recon_sc.pdf
} > "$OUT/recon.txt" 2>&1
cat "$OUT/recon.txt"; send "MIROVIA recon figures" "$OUT/recon.txt"
fi
log "all done; figures in $(pwd)/results/paper1/"
