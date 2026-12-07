# linh_dev results (from-scratch runs on RunPod RTX 4090)

Every number is test WF1 (mean ± std over 5 seeds); in brackets the valid WF1 used for selection.
IEMOCAP: leave-one-session-out (test = session 5, valid = 10% of sessions 1-4 dialogues). MELD: official split.
`run_summaries/` holds `config.json` + `summary.json` of every finished run; `summary_*.txt` are the
`scripts/summarize_runs.py` tables of each run directory (`upgrade` = main runs).

## Encoder cross-fitting (IEMOCAP)
The RoBERTa / WavLM encoders were fine-tuned on sessions 1-4, so the training features carried the labels
(out-of-fold DiMMER on sessions 1-4: 94-96 WF1). `cf_*` features: each session 1-4 encoded by encoders fine-tuned
without it (`scripts/run_crossfit_enc.sh`); session 5 unchanged.

## IEMOCAP 4-class (hap+exc, sad, neu, ang), cross-fitted features
| model | test WF1 |
|---|---|
| DiMMER + speaker-split graph (`iemo4_cf_aft_graph_prespk`, best valid 85.65) | **88.89 ± 0.28** |
| DiMMER + graph + SupCon 0.3 (`..._sc03`) | 89.19 ± 0.35 (85.22) |
| CORECT | 88.73 ± 0.28 (85.54) |
| DiGemo | 88.21 ± 0.42 (86.35) |
| DiMMER (`iemo4_cf_aft`) | 86.62 ± 0.52 (83.42) |
| M3NET | 85.43 ± 0.74 (86.40) |

## IEMOCAP 6-class, cross-fitted features
| model | test WF1 |
|---|---|
| CORECT | **72.04 ± 1.49** (69.88) |
| DiMMER + graph + SupCon 0.3 + DropEdge 0.25 (`cf_aft_graph_prespk_sc03ed25`, best valid 69.38) | 71.93 ± 0.68 |
| DiMMER + speaker-split graph | 71.55 ± 1.17 (68.79) |
| DiGemo | 70.76 ± 1.93 (71.55) |
| DiMMER (`cf_aft`) | 69.79 ± 0.22 (67.79) |
| M3NET | 69.02 ± 1.31 (68.45) |
| paper (Table 3) | 71.40 |

## MELD
| model | test WF1 |
|---|---|
| DiMMER base (`meld_rft_wavlm`) | 65.60 ± 0.23 (67.22) |
| + graph (parallel branch) | 65.65 ± 0.19 (67.45) |
| + OGM-GE / R-Drop / SupCon / SAM | 65.40 - 65.61 |
| text-encoder cross-fitting (`cf`) | 64.38 ± 0.38 (64.89) |
| paper (Table 4) | 67.18 |

## What did not help (IEMOCAP, within noise or worse)
gated / gated_moe fusion, hyper-parameter + self-distillation sweep (`summary_sweep4.txt`), LLM teacher and
DiMMER-LLM (Qwen2.5 1.5B / 7B, `summary_llm.txt`), EMA, graph dropout 0.7, OGM-GE (worse), R-Drop, SAM.
