#!/bin/bash
# Set up a Python environment on a Jetson Orin for scripts/infer_jetson.py.
#
#   bash scripts/setup_jetson.sh                 # venv in ~/venvs/dimmer, then a quick smoke test
#   VENV=~/my_env bash scripts/setup_jetson.sh
#
# PyTorch must be a CUDA build matching the JetPack release (a plain `pip install torch` gives a CPU-only build).
# Defaults:
#   JetPack 7 (L4T R38/R39, CUDA 13.x, Python 3.12): upstream SBSA (aarch64) wheels, https://download.pytorch.org/whl/cu132
#   JetPack 6 (L4T R36, CUDA 12.6)                 : torch 2.8.0 from https://pypi.jetson-ai-lab.io/jp6/cu126
#   JetPack 5 (L4T R35)                            : NVIDIA wheel torch 2.1.0 (JetPack 5.1.2, Python 3.8)
# Override for another release:  TORCH_INDEX=<index url> TORCH_VERSION=<version>  or  TORCH_WHEEL=<url/path .whl>
set -e
cd "$(dirname "$0")/.."
VENV=${VENV:-$HOME/venvs/dimmer}

L4T=$(head -n 1 /etc/nv_tegra_release 2>/dev/null || true)
echo "L4T: ${L4T:-unknown}"
case "$L4T" in
  *R38*|*R39*) JP=7 ;;
  *R36*) JP=6 ;;
  *R35*) JP=5 ;;
  *) JP=unknown ;;
esac
echo "JetPack: $JP | python: $(python3 --version)"

if ! python3 -m ensurepip --version >/dev/null 2>&1; then   # Ubuntu ships python3 without venv / ensurepip
  PYV=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
  echo "installing python${PYV}-venv (sudo)"
  sudo apt-get update && sudo apt-get install -y "python${PYV}-venv"
fi
[ -x "$VENV/bin/pip" ] || python3 -m venv --clear "$VENV"   # (re)create if missing or left broken by a failed run
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -U pip wheel
case "$JP" in
  5|6) NUMPY="numpy<2" ;;   # the JetPack 5/6 torch wheels are built against NumPy 1.x
  *) NUMPY="numpy" ;;
esac
pip install "$NUMPY"

if [ -n "$TORCH_WHEEL" ]; then
  pip install "$TORCH_WHEEL"
elif [ -n "$TORCH_INDEX" ]; then
  pip install "torch==${TORCH_VERSION:?set TORCH_VERSION with TORCH_INDEX}" --index-url "$TORCH_INDEX"
elif [ "$JP" = 7 ]; then
  # Orin on JetPack 7 runs the upstream SBSA builds; pre-releases as fallback, deps (numpy, ...) still from PyPI
  pip install torch --index-url https://download.pytorch.org/whl/cu132 \
    || pip install --pre torch --extra-index-url https://download.pytorch.org/whl/cu132
elif [ "$JP" = 6 ]; then
  pip install "torch==${TORCH_VERSION:-2.8.0}" --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
elif [ "$JP" = 5 ]; then
  sudo apt-get install -y libopenblas-dev
  pip install https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
else
  echo "Unknown JetPack release: set TORCH_INDEX + TORCH_VERSION or TORCH_WHEEL (see NVIDIA 'PyTorch for Jetson')" >&2
  exit 1
fi

pip install torch_geometric scikit-learn scipy "$NUMPY"

python - <<'EOF'
import numpy, torch, torch_geometric, sklearn, scipy
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| numpy", numpy.__version__,
      "| torch_geometric", torch_geometric.__version__)
assert torch.cuda.is_available(), "CUDA not available: this torch is a CPU-only build (wrong wheel / index)"
print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0),
      "| torch built for", torch.cuda.get_arch_list())
EOF

echo "smoke test (all models, 1 timed pass):"
python scripts/infer_jetson.py --warmup 1 --repeats 1
echo
echo "done. Activate with:  source $VENV/bin/activate"
echo "full run:             sudo nvpmodel -m 0 && sudo jetson_clocks && python scripts/infer_jetson.py --out results/jetson_orin.json"
