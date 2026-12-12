# Environment of the linh_dev runs (RunPod RTX 4090 / A6000). Code and data are NOT in the image:
# the code comes from this repository, the features / runs from a volume (see docker/README.md).
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

RUN apt-get update -qq && apt-get install -y -qq ffmpeg tmux rsync && rm -rf /var/lib/apt/lists/*

# same versions as every result in results/linh_dev (torch stays 2.4.1: later pip installs must not upgrade it)
RUN pip install --no-cache-dir -q \
      "torch==2.4.1" "transformers==4.44.2" "peft==0.12.0" "accelerate==0.34.2" "torch_geometric==2.6.1" \
      scikit-learn scipy soundfile librosa opencv-python-headless imageio-ffmpeg sentencepiece protobuf \
      tqdm pytest gdown huggingface_hub

ENV HF_HOME=/workspace/hf \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    OMP_NUM_THREADS=2
WORKDIR /workspace
