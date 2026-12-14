# DiMMER: Efficient Emotion Recognition in Conversation via Distilled Bidirectional State Space Models

DiMMER is a compact model (5.3 M parameters, 0.62 GFLOPs per IEMOCAP dialogue) for multimodal emotion recognition
in conversation. Each modality (text, audio, visual) is encoded over the whole dialogue by a **Compact Bi-Mamba
Context Block (CBMB)**, the three streams are fused by a **Residual Cross-modal Attention Fusion (RCAF)**, and the
unimodal and fused classifiers are trained jointly with **mutual collaborative learning** (cross-entropy plus KL
agreement among the heads).

| Dataset | WA | WF1 |
|---|---|---|
| IEMOCAP (6 classes, session 5 test) | 71.39 | 71.40 |
| MELD (7 classes) | 68.05 | 67.28 |

## Architecture

```
x_m ∈ R^{L×d_m}, m ∈ {t, a, v}                    utterance features of a dialogue of L utterances
U_m = Conv1D_m(Dropout(LN(x_m))) + PE + SE(speaker)                          input embedding, d = 256
CBMB:  S_m = BiSSM(LN U_m) + U_m           BiSSM = Mamba2 forward + Mamba2 backward on the flipped dialogue
       H_m = ConvFFN(LN S_m) + S_m          ConvFFN = Linear - GELU - depthwise Conv1D (k = 5) - Linear
RCAF:  H_F = Linear([H_t ; H_a ; H_v])
       O_m = LN(MHA_m(H_m, H_F, H_F) + H_m),     O_x = O_t + O_a + O_v
Heads: Ŷ_m = Classifier_m(O_m), m ∈ {t, a, v, x}
Loss:  L = CE(Ŷ_x) + λ1 Σ_m CE(Ŷ_m) + λ2 Σ_m mean_{k≠m} KL(P_m^τ ‖ P_k^τ),   λ1 = 0.25, λ2 = 0.5
```

| Component | Code |
|---|---|
| Input embedding, model, checkpoint loading | `dimmer/model.py` |
| CBMB (BiSSM + ConvFFN), RCAF, classifiers, ablation encoders | `dimmer/modules.py` |
| Mamba2 (pure-PyTorch SSD; `mamba_ssm` kernels if installed) | `dimmer/mamba2.py` |
| Collaborative-learning loss | `dimmer/losses.py` |
| Branch-wise Adam optimizers | `dimmer/optim.py` |
| Dataset, LOSO split | `dimmer/data.py` |
| Frozen feature encoders | `dimmer/encoders.py` |

## Installation

```bash
pip install torch transformers scikit-learn soundfile scipy pillow opencv-python tqdm matplotlib  # + mamba-ssm (optional)
pip install torch_geometric          # baselines only (M3NET, CORECT)
python -m pytest -q tests
```

Tested with Python 3.8, PyTorch 1.12.1, transformers 4.29.2.

## Features

**IEMOCAP**

```bash
python scripts/build_iemocap_manifest.py --root /data/IEMOCAP_full_release --out_dir data/iemocap \
    --female_side left --n_frames 8 --face_detect
python scripts/extract_features.py --manifest data/iemocap/iemocap.jsonl --out feats/iemocap.pkl \
    --labels hap,sad,neu,ang,exc,fru --device cuda
python scripts/finetune_text.py --manifest data/iemocap/iemocap.jsonl --labels hap,sad,neu,ang,exc,fru \
    --base_feats feats/iemocap.pkl --out feats/iemocap_rft.pkl --model roberta-large \
    --loso_session 5 --freeze_layers 8 --save_model feats/rft_model
python scripts/dump_audio_layers.py --manifest data/iemocap/iemocap.jsonl --model microsoft/wavlm-large \
    --out feats/iemocap_wavlm_large_layers.npz
python scripts/probe_layers.py --layers feats/iemocap_wavlm_large_layers.npz --data feats/iemocap.pkl \
    --base_feats feats/iemocap_rft.pkl --out feats/iemocap_rft_wavlm.pkl
```

Text: RoBERTa-large fine-tuned with ±8 utterances of dialogue context. Audio: WavLM-large, layers selected by
cross-validation on the training sessions. Visual: CLIP ViT-B/32 on 8 frames of the speaker.
`--check_layout` of `build_iemocap_manifest.py` saves one frame per session to check on which side each actor sits.

**MELD**: the same steps with `scripts/build_meld_manifest.py --root /data/MELD.Raw --audio_root /data/MELD_audio
--out_dir data/meld`, labels `neutral,surprise,fear,sadness,joy,disgust,anger` and no `--loso_session`; output
`feats/meld_rft_wavlm.pkl`.

## Training and evaluation

```bash
python scripts/train.py --data feats/iemocap_rft_wavlm.pkl --dataset iemocap --seed 65
python scripts/train.py --data feats/meld_rft_wavlm.pkl --dataset meld --seed 2
python scripts/ensemble.py runs/<run_dir>/*          # optional: ensemble of several seeds
```

IEMOCAP is evaluated leave-one-session-out (test: session 5; 10% of the training dialogues are held out for model
selection). The best epoch is the one with the lowest validation loss among the epochs whose validation WF1 is
within 0.5 of the best (`--select wf1` for the highest validation WF1). Each run writes `config.json`, `log.json`
(per-epoch metrics and confusion matrices), `best.pt`, `best_probs.npz` and `summary.json` under `runs/`.

A trained checkpoint is loaded with

```python
from dimmer import DiMMER
model = DiMMER.from_checkpoint("runs/<run_dir>/best.pt").eval()
logits = model({"t": x_t, "a": x_a, "v": x_v}, speakers, mask)   # logits["x"]: fused prediction
```

**Ablations** (flags of `scripts/train.py`):

| Study | Flags |
|---|---|
| Modalities | `--modalities t`, `--modalities t,a`, ... |
| Context encoder | `--context_encoder transformer`, `--context_encoder gru` |
| CBMB sub-blocks | `--no_ssm`, `--unidirectional`, `--no_ffn`, `--n_layers N` |
| Fusion, embeddings | `--no_rcaf`, `--no_pe`, `--no_speaker` |
| Loss weights | `--lambdas λ1,λ2` (e.g. `0,0.5` without unimodal CE, `0.25,0` without KL), `--detach_teacher` |

## Complexity and edge inference

`scripts/infer_jetson.py` runs DiMMER, M3NET, CORECT and DiGemo on the IEMOCAP test set (batch = one dialogue,
FP32) and reports WA / UA / WF1, parameters, GFLOPs per dialogue (matmul FLOPs counted by `torch.profiler` with
cuDNN off), latency, throughput, peak memory, energy (Jetson INA3221 or NVML) and latency versus dialogue length.
It expects the checkpoints in `weights/` and the test split of each model's features in `data/iemocap_test/`
(`dimmer_iemocap_test.pkl`, `digemo_m3net_iemocap_test.pkl`, `corect_iemocap_test.pkl`).

```bash
bash scripts/setup_jetson.sh && source ~/venvs/dimmer/bin/activate
sudo nvpmodel -m 0 && sudo jetson_clocks
python scripts/infer_jetson.py --lengths 10,20,50,100,150,200 --out results/jetson.json
python scripts/plot_latency_scaling.py results/jetson.json:"Jetson AGX Orin" --out figures/latency_scaling
```

## Figures

```bash
python scripts/plot_radar.py --dataset iemocap                     # per-class F1 of all models
python scripts/plot_lambda_ablation.py                             # loss-weight ablation
python scripts/plot_tsne.py --run runs/<run_dir> --out figures/IEMOCAP_tsne
python scripts/plot_tsne_baselines.py                              # IEMOCAP baselines (weights/)
python scripts/extract_meld_baselines.py --model m3net --repo ../M3NET --feats <meld features> --seed <s> \
    --out results/tsne/meld_m3net.npz                              # MELD baselines, from their repositories
python scripts/plot_tsne_compare.py --dataset iemocap --dimmer_run runs/<run_dir>
```

## Repository layout

```
dimmer/        model, loss, optimizers, data loading, feature encoders
scripts/       feature extraction, training, inference / complexity, figures
tests/         unit tests (python -m pytest -q tests)
weights/       IEMOCAP checkpoints of DiMMER and of the baselines (seed 260) used by infer_jetson.py
baselines/     model code of M3NET, CORECT and DiGemo (copies of their public implementations), for the
               complexity and t-SNE comparisons
```

## Acknowledgements

The CBMB and the collaborative-learning objective build on BiSSM-CL (Li et al., *Information Fusion* 135 (2026)
104455). The baseline code in `baselines/` belongs to the authors of M3NET, CORECT and DiGemo; please cite their
papers and follow their licences when using it.
# DiMMER
