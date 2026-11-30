# DiMMER: Efficient Emotion Recognition in Conversation via Distilled Bidirectional State Space Models

DiMMER is a compact model for multimodal emotion recognition in conversation. It builds on BiSSM-CL
(Li et al., *Information Fusion* 135 (2026) 104455), re-implemented here from the paper since no code is public,
and extends it with:

1. **Context-aware features**: RoBERTa-large fine-tuned with ±8 utterances of dialogue context (text), WavLM-large
   layers selected by cross-validation (audio), CLIP ViT-B/32 on the speaker's face (visual).
2. **Stable input embedding**: LayerNorm before the projection and a small speaker-embedding initialisation, which
   prevent the single-class collapse of the original design.
3. **Residual cross-modal fusion**: `O_m = LN(MHA(H_m, H_F, H_F) + H_m)`.
4. **Mutual collaborative learning**: KL terms without detached teacher, loss weights λ1 = 0.25 (unimodal CE) and λ2 = 0.5 (KL).
5. **Compact configuration**: 5.3 M parameters (d = 256) instead of 79 M.

## Architecture

```
x_m ∈ R^{L×d_m}, m ∈ {t, a, v}                                    utterance features of a dialogue
U_m  = Conv1D_m(Dropout(LN(x_m)))                                 (Eq. 1)    d_m → 256
Û_m  = U_m + PE + SE(speaker)                                     (Eq. 2-5)
S'_m = Bi-SSM(LN Û_m) + Û_m      Bi-SSM = Mamba2 forward + flipped Mamba2 backward   (Eq. 10)
H_m  = ConvFFN(LN S'_m) + S'_m   ConvFFN = Linear-GELU-DwConv5-Linear                (Eq. 11-12)
H_F  = Linear([H_t ; H_a ; H_v])                                  (Eq. 13)
O_m  = LN(MHA_m(H_m, H_F, H_F) + H_m),  O_x = O_t + O_a + O_v     (Eq. 14-15)
L    = CE(Ŷ_x) + λ1·Σ_m CE(Ŷ_m) + λ2·Σ_m (1/3) Σ_{k≠m} KL(P_m^τ ‖ P_k^τ),  λ1 = 0.25, λ2 = 0.5   (Eq. 17-25)
```

| Component | Code |
|---|---|
| Projection, PE, speaker embedding | `dimmer/model.py` |
| LRBM (Bi-SSM + ConvFFN), MCAF, classifiers | `dimmer/modules.py` |
| Mamba2 (pure-PyTorch SSD; `mamba_ssm` kernels if installed) | `dimmer/mamba2.py` |
| Collaborative-learning loss | `dimmer/losses.py` |
| Branch-wise Adam optimizers | `dimmer/optim.py` |

The diagram is in `figures/dimmer_workflow.drawio` (draw.io / diagrams.net).

## Results

IEMOCAP (6 classes): leave-one-session-out, Session 5 for testing only, 10% of the Session 1-4 dialogues for
validation. MELD (7 classes): official split. The epoch is selected on validation data. Mean ± std over
**5 random seeds**.

| Dataset | WA | UA | WF1 |
|---|---|---|---|
| IEMOCAP | 70.17 ± 0.73 | 67.18 ± 1.01 | 69.97 ± 0.87 |
| MELD | 67.74 ± 0.17 | 48.82 ± 0.36 | 66.94 ± 0.06 |

**Ablations** (WF1, mean of 3 seeds)

| Modalities | T | A | V | A+T | A+V | V+T | A+T+V |
|---|---|---|---|---|---|---|---|
| IEMOCAP | 67.85 | 57.49 | 34.51 | 70.40 | 56.68 | 68.43 | 70.21 |
| MELD | 66.36 | 46.17 | 31.67 | 66.82 | 45.74 | 66.64 | 66.95 |

| Variant | Full | w/o Bi-SSM | Forward SSM | w/o LRBM | w/o MCAF | w/o PE | w/o speaker |
|---|---|---|---|---|---|---|---|
| IEMOCAP | 70.21 | 70.00 | 70.14 | 69.99 | 69.49 | 69.37 | 69.89 |
| MELD | 66.95 | 66.95 | 66.81 | 66.87 | 67.07 | 66.98 | 66.72 |

## Installation

```bash
pip install torch transformers scikit-learn soundfile scipy pillow opencv-python tqdm   # + mamba-ssm (optional)
pip install torch_geometric          # baselines only (M3NET, CORECT)
python -m pytest -q tests
```

Tested with Python 3.8, PyTorch 1.12.1, transformers 4.29.2.

## Usage

**IEMOCAP features**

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

**MELD features**: the same steps with `scripts/build_meld_manifest.py --root /data/MELD.Raw --audio_root
/data/MELD_audio --out_dir data/meld`, labels `neutral,surprise,fear,sadness,joy,disgust,anger` and no
`--loso_session`; output `feats/meld_rft_wavlm.pkl`.

**Training and evaluation**

```bash
python scripts/train.py --data feats/iemocap_rft_wavlm.pkl --dataset iemocap --seed 0
python scripts/train.py --data feats/meld_rft_wavlm.pkl --dataset meld --seed 0
python scripts/ensemble.py runs/<run_dir>/*          # ensemble of several seeds
```

Each run saves `config.json`, `log.json` (per-epoch metrics and confusion matrices), `best.pt`, `best_probs.npz` and
`summary.json` under `runs/`.

**Ablations**: `--modalities t,a`, `--no_ssm`, `--unidirectional`, `--n_layers 0`, `--no_mcaf`, `--no_pe`,
`--no_speaker`, `--lambdas λ1,λ2`, `--detach_teacher`.

**Jetson inference and complexity** (DiMMER, M3NET, CORECT, DiGemo on the IEMOCAP test set; checkpoints in
`weights/`, test features in `data/iemocap_test/`):

```bash
bash scripts/setup_jetson.sh && source ~/venvs/bissm/bin/activate
sudo nvpmodel -m 0 && sudo jetson_clocks
python scripts/infer_jetson.py --lengths 10,20,50,100,150,200 --out results/jetson_orin.json
python scripts/plot_latency_scaling.py results/jetson_orin.json:"Jetson AGX Orin" --out figures/latency_scaling
```

It reports WA / UA / WF1, parameters, GFLOPs, latency, throughput, peak memory, energy (J) and latency versus
dialogue length.

## Citation

```bibtex
@article{li2026bissmcl,
  title   = {BiSSM-CL: Enhanced multimodal emotion recognition in conversation with bidirectional state space model and collaborative learning},
  author  = {Li and others},
  journal = {Information Fusion},
  volume  = {135},
  pages   = {104455},
  year    = {2026},
  doi     = {10.1016/j.inffus.2026.104455}
}
```
