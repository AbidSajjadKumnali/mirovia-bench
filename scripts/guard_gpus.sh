#!/usr/bin/env bash
# Guard the multi-coil run on a shared DGX.
#  - When the run starts: one broadcast (wall) telling logged-in users which GPUs are in use.
#  - Every minute: if another user's job appears on those GPUs, send that user one polite
#    terminal note (write) and send the phone an urgent alert. The runner also flags such
#    runs, so their energy numbers are left out of the statistics.
#  - If the run's processes disappear before "multi-coil run finished", send an urgent alert.
# Other normal users cannot stop this run anyway (Linux allows that only to the owner and root);
# this script makes sure you hear about it at once if anything goes wrong.
#   bash scripts/guard_gpus.sh <ntfy-topic> [log-file]        (inside tmux, next to the run)
#   START_PAT=... END_PAT=... bash scripts/guard_gpus.sh ...   for runs with other log lines
set -uo pipefail
TOPIC=${1:?usage: guard_gpus.sh <ntfy-topic> [log-file]}
LOG=${2:-run_mc.log}
START_PAT=${START_PAT:-starting the multi-coil run on GPUs}   # log line that marks the start (and names the GPUs)
END_PAT=${END_PAT:-multi-coil run finished}
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${MIROVIA_ENV:-/raid/abid-dataset/envs/mirovia}/bin/activate"
ME=$(id -un)
log() { echo "$(date +%H:%M:%S) $*"; }
note() { curl -s -H "Title: $1" -d "$2" "ntfy.sh/$TOPIC" >/dev/null || true; }
urgent() { curl -s -H "Title: $1" -H "Priority: urgent" -H "Tags: rotating_light" -d "$2" "ntfy.sh/$TOPIC" >/dev/null || true; }
finished() { grep -q "$END_PAT" "$LOG" 2>/dev/null; }

gpu_procs() {  # lines "gpu pid user" for every compute process on the given GPUs
  python - "$1" <<'PY'
import subprocess, sys, pynvml
pynvml.nvmlInit()
for g in sys.argv[1].split(","):
    h = pynvml.nvmlDeviceGetHandleByIndex(int(g))
    for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
        user = subprocess.run(["ps", "-o", "user=", "-p", str(p.pid)],
                              capture_output=True, text=True).stdout.strip() or "?"
        print(g, p.pid, user)
PY
}

log "guard: waiting for the run to start (watching $LOG for: $START_PAT)"
until grep -q "$START_PAT" "$LOG" 2>/dev/null; do sleep 60; done
GPUS=$(grep -o "on GPUs [0-9,]*" "$LOG" | tail -1 | awk '{print $3}')
MSG="MIROVIA research benchmark (Abid Sajjad Kumnali, M.Tech) is measuring GPU energy on GPU(s) $GPUS for the next few hours. Another job on these GPUs spoils the measurement - please use a different GPU, or contact Abid. Thank you."
echo "$MSG" | wall 2>/dev/null || true
log "guard: on, GPUs $GPUS"
note "MIROVIA guard on" "Watching GPUs $GPUS. Urgent alert if another job lands there or the run stops early."

declare -A warned=()
sleep 120   # give the workers time to start
while ! finished; do
  if ! pgrep -u "$ME" -f "mirovia_bench\.(launch|runner)" >/dev/null; then
    sleep 30; finished && break
    urgent "MIROVIA run STOPPED" "The run's processes are gone before it finished ($(date +%H:%M)). Last log lines: $(tail -5 "$LOG")"
    log "guard: run stopped early"; exit 1
  fi
  while read -r g pid user; do
    [ -z "${pid:-}" ] && continue
    [ "$user" = "$ME" ] && continue
    [ -n "${warned[$pid]:-}" ] && continue
    warned[$pid]=1
    echo "$MSG" | write "$user" 2>/dev/null || true
    urgent "MIROVIA GPU $g shared" "User $user started PID $pid on GPU $g at $(date +%H:%M). Energy runs during this time are flagged and left out. Note sent to $user."
    log "guard: $user PID $pid on GPU $g"
  done < <(gpu_procs "$GPUS")
  sleep 60
done
note "MIROVIA guard off" "Run finished at $(date +%H:%M)."
log "guard: run finished"
