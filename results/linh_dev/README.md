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

## What did not help (within noise or worse)
gated / gated_moe fusion, hyper-parameter + self-distillation sweep (`summary_sweep4.txt`), LLM teacher and
DiMMER-LLM (Qwen2.5 1.5B / 7B, `summary_llm.txt`), EMA, graph dropout 0.7, OGM-GE (worse), R-Drop, SAM,
CRF on MELD with the base features, a single stronger MELD text encoder.
