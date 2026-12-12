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

echo "== 2. DDS official code (Chung, Lee & Ye, ICLR 2024) -> third_party/DDS"
mkdir -p third_party
if [ ! -d third_party/DDS ]; then
  git clone https://github.com/HJ-harry/DDS.git third_party/DDS
fi
( cd third_party/DDS && git rev-parse HEAD > ../DDS.commit )

echo "== 3. Model weights"
mkdir -p weights third_party/DDS/exp/vp
get() {  # url, destination: download once, and refuse a web page saved as a model
  if [ -s "$2" ] && [ "$(head -c 1 "$2")" != "<" ]; then echo "   have $2"; return; fi
  rm -f "$2"
  curl -L --fail -A "Mozilla/5.0" "$1" -o "$2"
  if [ "$(head -c 1 "$2")" = "<" ]; then
    echo "ERROR: $2 is a web page, not a model (link dead?): $(grep -o '<title>[^<]*' "$2" | head -1)"
    mv "$2" "$2.html"; exit 1
  fi
}
get https://dl.fbaipublicfiles.com/fastMRI/trained_models/unet/knee_sc_leaderboard_state_dict.pt weights/knee_sc_leaderboard_state_dict.pt
get https://dl.fbaipublicfiles.com/fastMRI/trained_models/varnet/knee_leaderboard_state_dict.pt  weights/knee_leaderboard_state_dict.pt
# From the authors' shared folder "ckpts_data_database" linked in the DDS README
# (the older single-file links in the README now say "File Deleted").
DDS_FOLDER=https://www.dropbox.com/scl/fo/mlkwofr24nmsnzixj5u4d
DDS_KEY=rlkey=p4bj5ny58tngsjd1j46iyoqh6
get "$DDS_FOLDER/AIfDTHJH5MpG4c6WUq5n-fA/fastmri_knee_320_complex_1m.pt?$DDS_KEY&dl=1" third_party/DDS/exp/vp/fastmri_knee_320_complex_1m.pt
# The authors' sample slice: only used to check the image scaling the model expects.
if [ ! -d third_party/DDS/indist_samples/MRI ]; then
  mkdir -p third_party/DDS/indist_samples
  ( curl -L --fail -A "Mozilla/5.0" "$DDS_FOLDER/AEc2nF4GEFHOX7QOW3aA0l0/data.zip?$DDS_KEY&dl=1" \
      -o third_party/DDS/indist_samples/data.zip \
    && python -c "import zipfile; zipfile.ZipFile('third_party/DDS/indist_samples/data.zip').extractall('third_party/DDS/indist_samples')" ) \
    || echo "   (sample data not available; not needed for the benchmark)"
fi

echo "== 4. Checks"
python - <<'PY'
import glob
import numpy as np
import pynvml
import torch

print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPUs", torch.cuda.device_count())
pynvml.nvmlInit()
for i in range(pynvml.nvmlDeviceGetCount()):
    h = pynvml.nvmlDeviceGetHandleByIndex(i)
    try:
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h); counter = "energy counter OK"
    except pynvml.NVMLError as e:
        counter = f"no energy counter ({e}); power integration will be used"
    print(f"  GPU {i}: {pynvml.nvmlDeviceGetName(h)} - {counter}")

for f in ["weights/knee_sc_leaderboard_state_dict.pt", "weights/knee_leaderboard_state_dict.pt",
          "third_party/DDS/exp/vp/fastmri_knee_320_complex_1m.pt"]:
    sd = torch.load(f, map_location="cpu")
    print(f"  checkpoint OK: {f} ({len(sd)} tensors)")

samples = sorted(glob.glob("third_party/DDS/indist_samples/**/slice/*.npy", recursive=True))
if samples:
    mags = [np.abs(np.load(s)) for s in samples]
    print(f"  DDS sample slices: {len(samples)}, |x| max over slices: "
          f"min {min(m.max() for m in mags):.3g}, median {np.median([m.max() for m in mags]):.3g}, "
          f"max {max(m.max() for m in mags):.3g}  (the scale the model was trained on)")
PY

echo "== 5. Unit tests"
python -m pytest -q tests

cat <<EOF

Setup done. Every new terminal:
  source $ENV/bin/activate && cd $REPO
  export DDS_DIR=$REPO/third_party/DDS MIROVIA_WEIGHTS=$REPO/weights
EOF
