# DiMMER: Efficient Bidirectional Mamba with Mutual Distillation for Multimodal Emotion Recognition in Conversation

> Official code repository for the paper **"DiMMER: Efficient bidirectional Mamba with mutual distillation for multimodal emotion recognition in conversation"** (preprint submitted to Elsevier).

<div align="center">

[![python](https://img.shields.io/badge/-Python_3.8-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![pytorch](https://img.shields.io/badge/Torch_1.12.1-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/previous-versions/)
[![cuda](https://img.shields.io/badge/-CUDA_11.3-green?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit-archive)

</div>

<p align="center">
<img src="https://img.shields.io/badge/Last%20updated%20on-14.12.2026-brightgreen?style=for-the-badge">
<img src="https://img.shields.io/badge/Written%20by-Nguyen%20Minh%20Nhut-pink?style=for-the-badge">
</p>

<div align="center">

[**Overview**](#overview) •
[**Highlights**](#highlights) •
[**Setup**](#setup) •
[**Quick Start**](#quick-start) •
[**Edge-Device Evaluation**](#edge-device-evaluation) •
[**Datasets**](#datasets) •
[**References**](#references) •
[**Citation**](#citation) •
[**Contact**](#contact)

</div>

## Overview
**DiMMER** is a distilled multimodal Mamba framework for ERC. It scans each modality in both directions with
Mamba-2, at a cost that grows linearly with dialogue length, fuses the modalities with a single residual
cross-modal attention layer, and strengthens every modality branch during training with modality-specific
supervision and a mutual Kullback–Leibler (KL) agreement. The auxiliary branches add no inference cost.

## Highlights

- **Compact Bi-Mamba Context Block (CBMB)**: a forward and a backward Mamba-2 scan give each utterance context from
  preceding and subsequent turns; a convolutional feed-forward network (ConvFFN) refines local patterns over five
  neighboring turns.
- **Residual Cross-Modal Attention Fusion (RCAF)**: each modality attends to a shared multimodal memory of the whole
  dialogue while keeping its own contextual representation through a residual connection.
- **Mutual distillation objective**: cross-entropy on the fused and the three modality-specific classifiers, plus a
  mutual KL term between the modality branches and the fused prediction; only the fused classifier is used at
  inference.
- **Small and fast**: 5.31M parameters and 0.62 GFLOPs per IEMOCAP dialogue; nearly constant latency for dialogues
  of up to 200 utterances on the NVIDIA Jetson Orin Nano and Jetson AGX Thor, and the lowest energy per test-set pass
  on the Jetson AGX Thor among the compared models.
- **Reproducible comparison**: the code of the reproduced baselines (CORECT, M3NET, DiGemo) and their IEMOCAP
  checkpoints are included for the complexity and edge-device measurements.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==1.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install transformers==4.29.2 scikit-learn soundfile scipy pillow opencv-python tqdm matplotlib
python -m pytest -q tests
```

Optional extras:

```bash
pip install mamba-ssm          # CUDA kernels for Mamba-2 (the pure-PyTorch path is used otherwise)
pip install torch_geometric    # only for the baselines (CORECT, M3NET)
```

## Quick Start
### 1) Train and evaluate

```bash
# IEMOCAP: sessions 1-4 for development (10% of the dialogues held out for validation), session 5 for testing
for s in 42 65 128 258 1025; do
  python scripts/train.py --data feats/iemocap_rft_wavlm.pkl --dataset iemocap --seed $s
done

# MELD: official train / validation / test splits
for s in 0 1 2 3 4; do
  python scripts/train.py --data feats/meld_rft_wavlm.pkl --dataset meld --seed $s
done
```

### 2) Use a trained model

```python
from dimmer import DiMMER

model = DiMMER.from_checkpoint("runs/<run_dir>/best.pt").eval()
logits = model({"t": x_t, "a": x_a, "v": x_v}, speakers, mask)   # x_m: (B, N, d_m), speakers / mask: (B, N)
pred = logits["x"].argmax(-1)                                     # fused prediction
```

## Edge-Device Evaluation

```bash
bash scripts/setup_jetson.sh && source ~/venvs/dimmer/bin/activate
sudo nvpmodel -m 0 && sudo jetson_clocks                  # MAXN mode, locked clocks
python scripts/infer_jetson.py --lengths 10,20,50,100,150,200 --out results/jetson.json
python scripts/plot_latency_scaling.py results/jetson.json:"Jetson AGX Thor" --out figures/latency_scaling
```

## References

- **Mamba-2**: T. Dao and A. Gu, "Transformers are SSMs: Generalized models and efficient algorithms through
  structured state space duality," ICML 2024.
- **BiSSM-CL**: Li et al., *Information Fusion* 135 (2026) 104455; the bidirectional SSM block and the collaborative
  objective build on this design.
- **CORECT**: C.-V. T. Nguyen et al., "Conversation understanding using relational temporal graph neural networks
  with auxiliary cross-modality interaction," EMNLP 2023.
- **M3NET**: F. Chen et al., "Multivariate, multi-frequency and multimodal: Rethinking graph neural networks for
  emotion recognition in conversation," CVPR 2023.
- **DiGemo**: H. K. Trang et al., "Towards effective multimodal emotion recognition in conversations via joint
  multi-graph learning and self-distillation," *Information Sciences* 761 (2027) 124138.

The code in `baselines/` belongs to the authors of CORECT, M3NET, and DiGemo; please cite their papers and follow
their licenses when using it.

## Citation

```bibtex
@article{nguyen2026dimmer,
  title   = {DiMMER: Efficient bidirectional Mamba with mutual distillation for multimodal emotion recognition in conversation},
  author  = {Nguyen, Nhut Minh and Nguyen, Bao Quoc and Trang, Hoang Khang and Nguyen, Thu Ky and Tran, Phuong-Nam and
             Le, Linh and Nguyen, Thanh Thi and Nguyen, Cuong Tuan and Pham, Nhat Truong and Dang, Duc Ngoc Minh},
  journal = {Preprint submitted to Elsevier},
  year    = {2026}
}
```

## Contact

- Nhut Minh Nguyen: nhutnm23@fe.edu.vn
- Duc Ngoc Minh Dang (corresponding author): ducdnm2@fe.edu.vn

AiTA Lab, Faculty of Information Technology, FPT University, Ho Chi Minh City, Vietnam.
