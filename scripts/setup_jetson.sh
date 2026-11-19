#!/bin/bash
# Set up a Python environment on a Jetson Orin for scripts/infer_jetson.py.
#
#   bash scripts/setup_jetson.sh                 # venv in ~/venvs/bissm, then a quick smoke test
#   VENV=~/my_env bash scripts/setup_jetson.sh
#
# PyTorch must be NVIDIA's Jetson build matching the JetPack release (a plain `pip install torch` gives a CPU-only
# build). Defaults:
#   JetPack 6 (L4T R36, CUDA 12.6): torch 2.8.0 from https://pypi.jetson-ai-lab.io/jp6/cu126
#   JetPack 5 (L4T R35)           : NVIDIA wheel torch 2.1.0 (JetPack 5.1.2, Python 3.8)
# Override for another release:  TORCH_INDEX=<index url> TORCH_VERSION=<version>  or  TORCH_WHEEL=<url/path .whl>
set -e
cd "$(dirname "$0")/.."
VENV=${VENV:-$HOME/venvs/bissm}

L4T=$(head -n 1 /etc/nv_tegra_release 2>/dev/null || true)
echo "L4T: ${L4T:-unknown}"
case "$L4T" in
  *R36*) JP=6 ;;
  *R35*) JP=5 ;;
  *) JP=unknown ;;
esac
echo "JetPack: $JP | python: $(python3 --version)"

python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -U pip wheel
pip install "numpy<2"          # the Jetson torch wheels are built against NumPy 1.x

if [ -n "$TORCH_WHEEL" ]; then
  pip install "$TORCH_WHEEL"
elif [ -n "$TORCH_INDEX" ]; then
  pip install "torch==${TORCH_VERSION:?set TORCH_VERSION with TORCH_INDEX}" --index-url "$TORCH_INDEX"
elif [ "$JP" = 6 ]; then
  pip install "torch==${TORCH_VERSION:-2.8.0}" --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
elif [ "$JP" = 5 ]; then
  sudo apt-get install -y libopenblas-dev
  pip install https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
else
  echo "Unknown JetPack release: set TORCH_INDEX + TORCH_VERSION or TORCH_WHEEL (see NVIDIA 'PyTorch for Jetson')" >&2
  exit 1
fi

pip install torch_geometric scikit-learn scipy "numpy<2"

python - <<'EOF'
import numpy, torch, torch_geometric, sklearn, scipy
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| numpy", numpy.__version__,
      "| torch_geometric", torch_geometric.__version__)
assert torch.cuda.is_available(), "CUDA not available: this torch is a CPU-only build (wrong wheel / index)"
print("GPU:", torch.cuda.get_device_name(0))
EOF

echo "smoke test (all models, 1 timed pass):"
python scripts/infer_jetson.py --warmup 1 --repeats 1
echo
echo "done. Activate with:  source $VENV/bin/activate"
echo "full run:             sudo nvpmodel -m 0 && sudo jetson_clocks && python scripts/infer_jetson.py --out results/jetson_orin.json"
