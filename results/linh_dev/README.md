# linh_dev results (from-scratch runs on RunPod RTX 4090)

Every number is test WF1 (mean ± std over 5 seeds); in brackets the valid WF1 used for selection.
IEMOCAP: leave-one-session-out (test = session 5, valid = 10% of sessions 1-4 dialogues). MELD: official split.
Baselines (CORECT, DiGemo, M3NET) are trained by `scripts/train_baseline.py` on exactly the same feature pickles,
split and metrics as DiMMER. "ens" = seed ensemble: average of the test probabilities of the 5 seeds, each at its
valid-selected epoch (`scripts/ensemble_seeds.py`, full table in `ensembles_upgrade.txt`).
`run_summaries/` holds `config.json` + `summary.json` of every finished run; `summary_*.txt` are the
`scripts/summarize_runs.py` tables of each run directory (`upgrade` = main runs).

## What was added to DiMMER
* **Multimodal relational graph** (`dimmer/graph.py`, `--graph pre --graph_speaker`): nodes = (utterance, modality),
  temporal edges in a window split by same / other speaker + cross-modal edges; RGCN + graph transformer, before MCAF.
* **Speaker-aware CRF** (`dimmer/crf.py`, `--crf 1`): linear-chain CRF on the fused logits z_t,
  s(y|x) = sum_t z_t[y_t] + sum_t A^{r_t}[y_{t-1}, y_t], r_t = 1[same speaker as t-1] (A^1: emotional inertia,
  A^0: contagion); loss log Z - log Z_gold (unlabelled utterances marginalised); prediction = forward-backward
  marginals.
* **Multi-view text** (MELD, `scripts/concat_text.py`): text features of 4 fine-tuned encoders (RoBERTa-large
  utterance-context fine-tuned = base, RoBERTa-large full, DeBERTa-v3-large full, DeBERTa-v3-large 8 frozen layers)
  concatenated. All baselines get the same input (M3NET: the 4 encoders as its 4 native text views).
* **Gated multi-view text** (`dimmer/views.py`, `--text_views 4 --view_drop 0.25`): per-view LayerNorm + projection
  h^k, per-utterance gate pi = softmax_k(w^T tanh(U h^k) + log m^k), u = sum_k pi^k h^k; view dropout m ~ Bernoulli.
* **Auxiliary objectives from the datasets' own labels** (`dimmer/aux.py`, `scripts/add_aux_labels.py`):
  L_aff = 1 - mean_d CCC(W O_x, VAD) on IEMOCAP (valence / arousal / dominance), CE on MELD sentiment
  (`--aux_aff`); emotion shift BCE on consecutive utterances (`--aux_shift`).
* **Cross-fitted ensemble distillation** (`--oof_fold k/K` teachers, `--distill GLOB` student): train dialogues
  split into 5 folds; per fold and seed (0, 1, 2) a teacher is trained on the other 4 folds and predicts the held-out
  one, so every soft target comes from a model that never saw that dialogue (valid / test untouched). Student loss
  L + beta tau^2 KL(q || softmax(log p_s / tau)), q = softmax(log mean-teacher p / tau), p_s = CRF marginals, tau = 2.
* SupCon on the fused states (`--supcon`), DropEdge (`--graph_edge_drop`); OGM-GE, R-Drop, SAM (did not help).

## Encoder cross-fitting (IEMOCAP)
The RoBERTa / WavLM encoders were fine-tuned on sessions 1-4, so the training features carried the labels
(out-of-fold DiMMER on sessions 1-4: 94-96 WF1). `cf_*` features: each session 1-4 encoded by encoders fine-tuned
without it (`scripts/run_crossfit_enc.sh`); session 5 unchanged.

## IEMOCAP 4-class (hap+exc, sad, neu, ang), cross-fitted features
| model | test WF1 | ens |
|---|---|---|
| DiMMER + graph + SupCon 0.3 (`iemo4_cf_aft_graph_prespk_sc03`) | **89.19 ± 0.35** (85.22) | **89.95** |
| DiMMER + graph + CRF (`..._graph_prespk_crf1`) | 89.16 ± 0.42 (85.59) | 89.70 |
| DiMMER + speaker-split graph (`..._graph_prespk`, best valid 85.65) | 88.89 ± 0.28 | 89.59 |
| CORECT | 88.79 ± 1.04 (85.68) | 89.37 |
| DiGemo | 88.21 ± 0.42 (86.35) | 88.22 |
| DiMMER + CRF (no graph) | 87.30 ± 0.57 (84.17) | 88.09 |
| DiMMER (`iemo4_cf_aft`) | 86.62 ± 0.52 (83.42) | 86.94 |
| M3NET | 85.38 ± 1.04 (86.31) | 86.48 |

## IEMOCAP 6-class, cross-fitted features
| model | test WF1 | ens |
|---|---|---|
| DiMMER + graph + CRF (`cf_aft_graph_prespk_crf1`) | **72.53 ± 1.46** (68.90) | 73.16 |
| DiMMER + graph + SupCon + DropEdge + CRF (`..._sc03ed25_crf1`) | 71.95 ± 1.58 (68.97) | **73.81** |
| DiMMER + graph + SupCon 0.3 + DropEdge 0.25 (`..._sc03ed25`, best valid 69.38) | 71.93 ± 0.68 | 73.36 |
| DiMMER + speaker-split graph | 71.55 ± 1.17 (68.79) | 72.22 |
| CORECT (run with saved probabilities; an earlier identical run: 72.04 ± 1.49) | 71.49 ± 1.34 (70.04) | 73.15 |
| DiGemo | 70.76 ± 1.93 (71.55) | 72.14 |
| DiMMER + CRF (no graph) | 70.52 ± 0.62 (67.87) | 71.03 |
| DiMMER (`cf_aft`) | 69.79 ± 0.22 (67.79) | 69.93 |
| M3NET | 69.22 ± 1.47 (68.46) | 70.64 |
| paper (Table 3) | 71.40 | |

The CRF adds +0.7 to +1.0 WF1 to DiMMER with and without the graph; on top of SupCon + DropEdge it adds nothing.
The margins over CORECT on IEMOCAP are within one seed std.

## MELD
| model | text features | test WF1 | ens |
|---|---|---|---|
| **DiMMER + graph (post) + CRF** (`mt_graph_post_crf1`) | multi-view (4 encoders) | **66.99 ± 0.35** (68.62) | **67.07** |
| DiMMER + graph (post) (`mt_graph_post`) | multi-view | 66.94 ± 0.31 (68.74) | 66.77 |
| DiMMER (`mt`, best valid 68.87) | multi-view | 66.86 ± 0.10 | 66.82 |
| DiGemo | multi-view | 66.03 ± 0.22 (68.86) | 66.18 |
| M3NET | multi-view (4 views) | 65.93 ± 0.19 (68.66) | 66.33 |
| CORECT | multi-view | 63.11 ± 0.72 (63.69) | 64.79 |
| DiMMER + graph (post) + CRF | base | 65.66 ± 0.21 (67.64) | 65.69 |
| DiMMER base (`meld_rft_wavlm`) | base | 65.60 ± 0.23 (67.22) | 65.67 |
| CORECT | base | 65.40 ± 0.38 (67.40) | 65.69 |
| DiGemo | base | 65.38 ± 0.18 (67.70) | 65.79 |
| M3NET | base | 65.16 ± 0.31 (66.96) | 65.56 |
| DiMMER, single stronger encoder (RoBERTa full / DeBERTa full / DeBERTa frozen-8) | one | 65.06 - 65.19 | |
| DiMMER + OGM-GE / R-Drop / SupCon / SAM | base | 65.40 - 65.61 | |
| DiMMER, text-encoder cross-fitting (`cf`) | base | 64.38 ± 0.38 (64.89) | |
| paper (Table 4) | | 67.18 | |

With multi-view text DiMMER is ~0.9 WF1 above the best baseline on the same features (std 0.1-0.35).

## IEMOCAP with cross-fitted multi-view text (4 encoders, `iemocap_mt_cf`), all models on the same features
| | DiMMER | DiGemo | M3NET | CORECT |
|---|---|---|---|---|
| 4-class (single / ens) | **89.81 ± 0.50 / 90.36** (gated views + graph + CRF, best valid 86.11) | 88.47 / 88.46 | 87.01 / 88.33 | 86.66 / 88.42 |
| 4-class, + L_aff (gamma 1) | 89.81 ± 0.51 / **90.69** | | | |
| 6-class (single / ens) | **72.46 ± 1.66 / 73.13** (concat + graph + CRF) | 70.34 / 70.79 | 70.07 / 72.36 | 69.63 / 70.88 |

Gated views vs concatenation: better on IEMOCAP 4-class (89.81 vs 88.92), worse on 6-class (71.51 vs 72.46) and on
MELD (66.31 - 66.61 vs 66.86; view dropout 0 / 0.25 / 0.5 = 66.31 / 66.49 / 66.61).

## Auxiliary objectives (on the best setting of each benchmark)
| | base | + L_aff 0.5 | + L_aff 1 | + L_shift 0.5 | + both 0.5 |
|---|---|---|---|---|---|
| IEMOCAP 6 (graph + CRF) | 72.53 ± 1.46 / 73.16 | 72.60 ± 0.46 / 73.37 | **72.66 ± 0.72 / 73.62** | 72.18 ± 0.46 / 73.21 | 72.59 ± 1.14 / 72.80 |
| IEMOCAP 4 (multi-view) | 89.81 ± 0.50 / 90.36 | 89.40 / 90.43 | **89.81 ± 0.51 / 90.69** | 89.23 / 89.97 | 89.50 / 90.29 |
| MELD (multi-view + graph + CRF) | 66.99 ± 0.35 / 67.07 | 66.90 / 66.86 | | 66.78 / 66.94 | 66.97 ± 0.20 / **67.29** |

(single ± std / seed ensemble.) The VAD multi-task mostly lowers the seed variance (IEMOCAP 6: std 1.46 -> 0.46-0.72)
and adds +0.3 to +0.5 to the ensembles; mean gains are within noise. Emotion shift alone slightly hurts.

## Cross-fitted ensemble distillation (on the best setting of each benchmark, 15 teachers each)
| | base | + KD beta 1 | + KD beta 3 |
|---|---|---|---|
| IEMOCAP 6 (graph + CRF + L_aff) | 72.66 ± 0.72 / 73.62 (68.94) | **73.18 ± 0.54** / 73.57 (70.25) | 72.81 ± 0.55 / 73.20 (69.46) |
| IEMOCAP 4 (multi-view + graph + CRF + L_aff) | **89.81 ± 0.51 / 90.69** (86.37) | 89.66 ± 0.41 / 90.22 | 89.75 ± 0.39 / 89.94 |
| MELD (multi-view + graph + CRF + L_aff + L_shift) | **66.97 ± 0.20 / 67.29** (68.80) | 66.65 ± 0.14 / 66.59 | 66.96 ± 0.11 / 66.95 |

(single ± std / seed ensemble (valid).) Distillation helps IEMOCAP 6-class (+0.5 single, valid +1.3; best single
model: +1.1 over CORECT, +1.8 over the paper) and nothing elsewhere: the teachers, trained on 4/5 of the data, are
not stronger than the student. Teacher runs: `summary_oof.txt`, `run_summaries/oof`.

## Further attempts (on the best setting of each benchmark)
| | IEMOCAP 6 | IEMOCAP 4 | MELD |
|---|---|---|---|
| best setting (above) | 72.66 ± 0.72 / 73.62 | **89.81 ± 0.51 / 90.69** | 66.97 ± 0.20 / **67.29** |
| + dynamic CRF transitions A_t = A^r + W[h_t*h_(t-1); abs(h_t-h_(t-1))] (`--crf_dyn`) | 72.86 ± 1.03 / 73.33 | 89.48 / 90.06 | 66.93 / 67.33 |
| + multi-view audio (cf_aft + frozen WavLM, `concat_modality.py`) | 72.26 / 73.59 | 89.07 / 89.96 | |
| + third audio view (frozen HuBERT-large, layers chosen on train / valid) | 71.14 / 71.51 | 88.62 / 89.39 | 66.89 / 66.85 |
| + sub-dialogue crop p 0.5 (`--crop 0.5 --crop_min 0.5`) | 72.84 ± 0.81 / **73.83** | 89.66 / 90.02 | **66.98** / 67.16 |
| + sub-dialogue crop p 1 (min 0.3) | 71.81 / 72.66 | 89.42 / 89.74 | |
| + crop p 0.5 + KD beta 1 | **73.32 ± 0.60** / 73.68 (69.77) | | |

Valid-fitted per-class decision biases (`calibrate_bias.py`, applied to DiMMER and the baselines alike) lower test
WF1 almost everywhere (e.g. IEMOCAP 6: 72.66 -> 71.68; `calibrate_bias.txt`): the valid split is too small.
All differences in this table are within about one seed std.

**Best single models (valid-selected, same features as the baselines):** IEMOCAP 6 73.32 (crop + KD; CORECT 71.49 -
72.04, paper 71.40), IEMOCAP 4 89.81 (CORECT 88.79), MELD 66.97 - 66.99 (DiGemo 66.03, paper 67.18).

## What did not help (within noise or worse)
gated / gated_moe fusion, hyper-parameter + self-distillation sweep (`summary_sweep4.txt`), LLM teacher and
DiMMER-LLM (Qwen2.5 1.5B / 7B, `summary_llm.txt`), EMA, graph dropout 0.7, OGM-GE (worse), R-Drop, SAM,
CRF on MELD with the base features, a single stronger MELD text encoder.

## MELD: LLM classifier (Qwen2.5-7B-Instruct, LoRA r 16) and late fusion with DiMMER
`scripts/llm_erc.py`: each utterance with 12 previous / 2 next utterances and speaker names; last-token state ->
linear head; 2 epochs, checkpoint chosen on valid. `scripts/fuse_llm.py`: p ~ exp((1-w) log p_DiMMER + w log p_LLM),
w chosen on valid; DiMMER = 5-seed ensemble of `meld_mt_graph_post_crf1_aff05sh05_c05`.

| model | valid WF1 | test WF1 |
|---|---|---|
| DiMMER 5-seed ensemble | 68.65 | 67.16 |
| Qwen2.5-7B LoRA, single seed (seeds 0 / 1 / 2) | 70.75 / 71.02 / 70.78 | 69.79 / 69.18 / 69.26 (69.41 ± 0.33) |
| Qwen2.5-7B, 3-seed ensemble | 71.32 | 70.14 |
| DiMMER + Qwen seed 0 (w 0.8) | 71.10 | 70.57 |
| **DiMMER + Qwen 3 seeds (w 0.95)** | 71.68 | **70.07** |

Caveat: the LLM may have seen *Friends* transcripts in pre-training (applies to every LLM-based MELD result).

### Qwen as the multimodal learner (`llm_erc.py --av`) and LLM features inside DiMMER
`--av`: the target utterance's audio (WavLM) and visual (CLIP) features are projected to two soft tokens placed
after the text prompt (soft-token dropout 0.1, learned null token); LoRA + projectors + head trained jointly.

| model | valid WF1 | test WF1 |
|---|---|---|
| Qwen text only, 3 seeds | 70.75 / 71.02 / 70.78 | 69.41 ± 0.33 (ens 70.14) |
| Qwen + audio/visual soft tokens, 3 seeds | 71.77 / 70.85 / 70.76 | 69.82 ± 0.82 (ens 70.22) |
| **DiMMER ens + Qwen-AV ens (w 0.85 on valid)** | 71.91 | **70.89** |
| DiMMER with Qwen last-token features as an extra text view (not cross-fitted), 5 seeds | 69.17 | 67.15 ± 0.35 (ens 67.33) |

The audio/visual tokens add +0.4 on average (within seed noise); the LLM text view adds little to DiMMER
(the train-split LLM features are fitted to the labels, train WF1 85).

### DiMMER-LLM on MELD (Qwen2.5-7B LoRA replaces MCAF; `train_llm.py`, branches initialised from `meld_mt` seed 0)
Per utterance the LLM reads `speaker: "transcript"` [T][A][V] soft tokens from the Bi-Mamba states + [EMO].
4 epochs: valid WF1 68.34 / 67.95 / 68.21 / 68.16, chosen epoch 1 -> **test 66.08** (below DiMMER 66.86 and the
standalone Qwen-AV learner 69.82). Train loss falls 1.46 -> 0.70 while valid stays flat: the soft tokens come from
branches already fitted to the train labels, so the LLM leans on them instead of the transcript.

### MELD: noise-robust and metric-aligned losses (best DiMMER setting, 5 seeds each)
`--task_loss gce` (generalized CE, L_q = (1 - p_y^q)/q, q 0.7), `--task_loss sce` (CE + RCE = CE + 4(1 - p_y)),
`--soft_f1 1` (1 - soft weighted F1 from expected TP/FP/FN over the batch).

| loss | valid WF1 | test WF1 | ens |
|---|---|---|---|
| CE (reference) | 68.60 | 66.98 ± 0.21 | 67.16 |
| GCE q 0.7 | 68.52 | 67.00 ± 0.17 | 67.17 |
| SCE | 68.66 | 67.05 ± 0.22 | 67.25 |
| CE + soft-F1 | 68.74 | 67.00 ± 0.20 | 67.26 |
| GCE + soft-F1 | 68.67 | 67.00 ± 0.16 | 67.32 |

No effect beyond noise (+0.02 to +0.07): with these features the training objective is not the bottleneck on MELD.

### MELD: why audio / visual add little
At the paper lr the audio and visual heads of DiMMER predict only `neutral` (test WF1 31.27 = majority class), while
a linear probe on the same features reaches audio 49.41 / visual 37.73. Fixes (5 seeds each, best setting):

| config | test WF1 fused | ens | head t / a / v (test WF1) |
|---|---|---|---|
| reference | 66.98 ± 0.21 | 67.16 | 65.97 / 31.27 / 31.27 |
| `--lr_av 1e-4` (own lr for the a / v branches) | 66.95 ± 0.21 | 67.09 | 65.94 / 48.08 / 39.31 |
| `--lr_av 1e-4 --kl_mode fused_teacher` | 66.86 ± 0.24 | 67.05 | 65.89 / 48.50 / 39.25 |
| audio = WavLM-large fine-tuned on MELD train (`aft`) | 66.95 ± 0.24 | 67.10 | 66.15 / 31.27 / 31.27 |
| frozen + fine-tuned WavLM (`maaft`) | 66.75 ± 0.22 | 66.76 | 66.25 / 31.27 / 31.30 |
| `aft` + `--lr_av 1e-4` | 66.92 ± 0.17 | 66.82 | 65.85 / **54.01** / 38.92 |

The branches now learn (audio head 31 -> 54, visual 31 -> 39) but the fused WF1 does not move: on MELD the
audio / visual evidence is redundant with the (context-aware) text features; the limit is the text understanding
and the label noise, not the acoustic or visual input.

## MELD: Qwen2.5-7B as a cross-fitted text encoder for DiMMER (best MELD result without changing DiMMER)
Train dialogues split into 4 folds; for each fold a Qwen2.5-7B LoRA classifier (`llm_erc.py --fold k`) is trained on
the other 3 folds (checkpoint on valid) and encodes the held-out fold (out-of-fold WF1 69.37 / 69.59 / 68.45 / 67.83);
valid / test are encoded by the Qwen model trained on all train dialogues (`meld_q7_s0`, test WF1 69.79).
The last-token state (3584-d) becomes the text feature of DiMMER (`add_llm_view.py --replace`); audio / visual and
the whole DiMMER model (graph post + CRF + L_aff + L_shift + crop) unchanged. `--distill`: Qwen out-of-fold
probabilities as teacher (`llm_oof.py`). Script: `scripts/stage2_llmcf.sh`.

| DiMMER text input (5 seeds) | valid WF1 | test WF1 | ens |
|---|---|---|---|
| 4 encoders (reference) | 68.60 | 66.98 ± 0.21 | 67.16 |
| 4 encoders + Qwen distillation | 68.60 | 66.82 ± 0.29 | 67.06 |
| 4 encoders + cross-fitted Qwen view | 68.26 | 66.79 ± 0.24 | 66.65 |
| 4 encoders + cross-fitted Qwen view + distillation | 69.52 | 67.84 ± 0.19 | 67.84 |
| **cross-fitted Qwen only** | 70.26 | **69.92 ± 0.26** | **70.35** |
| cross-fitted Qwen only + distillation | 70.67 | **70.01 ± 0.18** | 70.04 |
| cross-fitted Qwen only + `--lr_av 1e-4` | 70.54 | 69.65 ± 0.28 | 70.15 |

+2.9 to +3.0 WF1 over the reference. Cross-fitting is what makes it work: the same Qwen features taken from a model
trained on all train dialogues add nothing (67.15, train-split features fitted to the labels, train WF1 85).
Concatenating the 4 non-cross-fitted encoders cancels the gain (the model follows their over-fitted train features).
Caveat: Qwen may have seen *Friends* transcripts in pre-training.

## IEMOCAP: Qwen2.5-7B as a cross-fitted text encoder (`scripts/run_iemocap_llmcf.sh`)
Qwen LoRA classifiers cross-fitted by session (fold k = session k, trained on the other 3 sessions, checkpoint on
their valid dialogues); session 5 encoded by the model trained on sessions 1-4. DiMMER config: speaker-split graph +
CRF + L_aff 1 + crop 0.5; `ref` = same config on the previous cross-fitted features, run on the same pod.

| | Qwen alone (test) | DiMMER ref (5 seeds) | DiMMER, Qwen text (5 seeds) |
|---|---|---|---|
| 6-class | 71.85 (valid 67.88) | 72.63 ± 0.61 / ens 73.45 (valid 69.02) | 71.79 ± 1.75 / ens 72.68 (valid 70.79) |
| 4-class | 85.54 (valid 87.48) | 88.77 ± 0.90 / ens 89.52 (valid 86.12) | 89.52 ± 0.70 / ens 90.04 (valid 87.54) |

Out-of-fold Qwen WF1 on sessions 1-4: 6-class 62.9 / 69.2 / 62.2 / 62.3, 4-class 76.7 / 83.0 / 80.6 / 81.2.
Unlike MELD, the Qwen text encoder does not help on IEMOCAP (6-class -0.8, 4-class +0.75, both within the seed
spread; the previous best 4-class model, gated 4-view text, is 89.81): IEMOCAP depends much more on the acoustic
channel, and the RoBERTa/DeBERTa text features with session cross-fitting are already as strong as Qwen's.

### MELD baselines on the same cross-fitted Qwen text features (`feats/meld_llmcf_aux.pkl`, 5 seeds)
| model | valid WF1 | test WF1 | ens |
|---|---|---|---|
| **DiMMER** (graph post + CRF + L_aff + L_shift + crop) | 70.26 | **69.92 ± 0.26** | **70.35** |
| DiMMER + Qwen distillation | 70.67 | 70.01 ± 0.18 | 70.04 |
| M3NET (text norms resized to 3584-d) | 69.64 | 68.51 ± 0.48 | 68.97 |
| DiGemo | 69.55 | 67.54 ± 1.32 | 68.27 |
| CORECT (authors' hyper-parameters, no input normalisation) | 52.20 | 53.90 ± 3.06 | 56.58 |
| CORECT + train-statistics z-score of every modality (`--norm_feats`) | 59.30 | 59.80 ± 1.11 | 64.69 |

On identical features DiMMER is +1.4 over M3NET and +2.4 over DiGemo, with the smallest seed spread. The Qwen
features lift the baselines too (M3NET 65.93 -> 68.51, DiGemo 66.03 -> 67.54), so the gain over the paper splits into
encoder (~+1.5 to +2.5 for all models) and model (+1.4 over the best baseline). CORECT collapses on the 3584-d
features with its original hyper-parameters (UA 32); z-scoring the inputs with train statistics lifts it to 59.80
(UA 38), still far below the other models (CORECT is also the weakest baseline on the 4-encoder features, 63.11).
