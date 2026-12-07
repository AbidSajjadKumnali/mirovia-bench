#!/usr/bin/env bash
# One-time setup on the DGX. Everything lives under /raid/abid-dataset.
#   bash scripts/setup_dgx.sh
# Safe to re-run: finished steps are skipped.
set -euo pipefail

ROOT=${MIROVIA_ROOT:-/raid/abid-dataset}
ENV=$ROOT/envs/mirovia
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"

echo "== 1. Python environment: $ENV"
if [ ! -d "$ENV" ]; then
  python3 -m venv "$ENV"
fi
# shellcheck disable=SC1091
source "$ENV/bin/activate"
python -m pip install --upgrade pip wheel
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "   installing PyTorch (CUDA 12.1 wheels; V100 is supported)"
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
fi
python -m pip install -r requirements.txt
python -m pip install -e .

echo "== 2. Score-MRI official code (Apache-2.0) -> third_party/score-MRI"
mkdir -p third_party
if [ ! -d third_party/score-MRI ]; then
  git clone https://github.com/HJ-harry/score-MRI.git third_party/score-MRI
fi
( cd third_party/score-MRI && git rev-parse HEAD > ../score-MRI.commit )

echo "== 3. Model weights -> weights/ and third_party/score-MRI/weights/"
mkdir -p weights third_party/score-MRI/weights
get() {  # url, destination
  if [ -s "$2" ]; then echo "   have $2"; else curl -L --fail -C - "$1" -o "$2"; fi
}
get https://dl.fbaipublicfiles.com/fastMRI/trained_models/unet/knee_sc_leaderboard_state_dict.pt weights/knee_sc_leaderboard_state_dict.pt
get https://dl.fbaipublicfiles.com/fastMRI/trained_models/varnet/knee_leaderboard_state_dict.pt  weights/knee_leaderboard_state_dict.pt
# Link from the authors' install.sh, with dl=1 so Dropbox serves the file itself.
get "https://www.dropbox.com/s/27gtxkmh2dlkho9/checkpoint_95.pth?dl=1" third_party/score-MRI/weights/checkpoint_95.pth

echo "== 4. Checks"
python - <<'PY'
import torch, pynvml
print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPUs", torch.cuda.device_count())
pynvml.nvmlInit()
for i in range(pynvml.nvmlDeviceGetCount()):
    h = pynvml.nvmlDeviceGetHandleByIndex(i)
    try:
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h); counter = "energy counter OK"
    except pynvml.NVMLError as e:
        counter = f"no energy counter ({e}); power integration will be used"
    try:
        disp = "DISPLAY" if pynvml.nvmlDeviceGetDisplayActive(h) else ""
    except pynvml.NVMLError:
        disp = ""
    print(f"  GPU {i}: {pynvml.nvmlDeviceGetName(h)} {disp} - {counter}")
PY
python -c "import torch; t=torch.load('third_party/score-MRI/weights/checkpoint_95.pth', map_location='cpu'); print('score-MRI checkpoint keys:', list(t)[:5])"

echo "== 5. Compile Score-MRI's CUDA ops once (needs nvcc), so parallel workers don't race"
command -v nvcc >/dev/null || { echo "nvcc not found: load the CUDA toolkit (e.g. 'module load cuda' or conda install -c nvidia cuda-nvcc) matching torch.version.cuda"; exit 1; }
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-7.0}   # V100 = compute capability 7.0
( cd third_party/score-MRI && python -c "import models.ncsnpp; print('Score-MRI CUDA ops compiled')" )

echo "== 6. Unit tests"
python -m pytest -q tests

cat <<EOF

Setup done. Every new terminal:
  source $ENV/bin/activate && cd $REPO
  export SCORE_MRI_DIR=$REPO/third_party/score-MRI MIROVIA_WEIGHTS=$REPO/weights
EOF
