#!/usr/bin/env bash
# Wait until enough GPUs are free of other users' jobs, then run the multi-coil track
# on exactly those GPUs and send the results to a phone via ntfy.
#   bash scripts/wait_and_run_mc.sh <ntfy-topic> [min_free_gpus]     (inside tmux)
# A GPU counts as free when it has no compute process at all, so energy readings
# are never shared with someone else's job.
set -uo pipefail
TOPIC=${1:?usage: wait_and_run_mc.sh <ntfy-topic> [min_free_gpus]}
MIN_FREE=${2:-2}
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${MIROVIA_ENV:-/raid/abid-dataset/envs/mirovia}/bin/activate"
log() { echo "$(date +%H:%M:%S) $*"; }
note() { curl -s -H "Title: $1" -d "$2" "ntfy.sh/$TOPIC" >/dev/null || true; }

free_gpus() {  # comma-separated indices of GPUs with no compute process
  python - <<'PY'
import pynvml
pynvml.nvmlInit()
free = [str(i) for i in range(pynvml.nvmlDeviceGetCount())
        if not pynvml.nvmlDeviceGetComputeRunningProcesses(pynvml.nvmlDeviceGetHandleByIndex(i))]
print(",".join(free))
PY
}

note "MIROVIA multi-coil queued" "Waiting for at least $MIN_FREE free GPUs."
while true; do
  F=$(free_gpus)
  n=$(echo "$F" | tr ',' '\n' | grep -c .)
  if [ "$n" -ge "$MIN_FREE" ]; then break; fi
  log "waiting: free GPUs [$F] (need $MIN_FREE)"
  sleep 300
done
log "starting the multi-coil run on GPUs $F"
note "MIROVIA multi-coil started" "GPUs $F at $(date +%H:%M)"

python -m mirovia_bench.launch --config configs/paper1_mc.yaml --gpus "$F"
log "multi-coil run finished"
python -m mirovia_bench.analyze results/paper1_sc results/paper1_mc --out results/paper1 > /dev/null
curl -s -H "Title: MIROVIA multi-coil per volume" --data-binary "$(python scripts/per_volume.py results/paper1_mc)" \
  "ntfy.sh/$TOPIC" >/dev/null || true
log "all done: results/paper1/report.md"
