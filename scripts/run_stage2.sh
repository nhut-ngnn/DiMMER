#!/usr/bin/env bash
# Stage 2: stronger features, then retrain DiMMER (5 seeds) on each new feature set.
# Heavy encoder fine-tuning runs one at a time; the small DiMMER trainings run in the background meanwhile.
#   bash scripts/run_stage2.sh            # results: python scripts/summarize_runs.py runs/upgrade
# Steps whose output already exists are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
CFG="${CFG:-}"          # extra train.py args (empty = paper/base config, the best one in stage 1)
IEMO_L=hap,sad,neu,ang,exc,fru
MELD_L=neutral,surprise,fear,sadness,joy,disgust,anger

train5() {  # train5 <dataset> <features> <tag>: 5 seeds in parallel, in the background
  local ds=$1 data=$2 tag=$3
  mkdir -p "$OUT/logs"
  (
    for s in $SEEDS; do
      [ -f "$OUT/${ds}_${tag}_seed$s/summary.json" ] && continue
      OMP_NUM_THREADS=2 python scripts/train.py --data "$data" --dataset "$ds" --seed "$s" --tag "$tag" \
        --out_dir "$OUT" $CFG > "$OUT/logs/${ds}_${tag}_seed$s.log" 2>&1 &
    done
    wait
    echo "TRAIN_DONE $ds $tag"
  ) &
}

# IEMOCAP: fine-tuned WavLM audio (already extracted) -> train
[ -f feats/iemocap_rft_aft.pkl ] || python scripts/finetune_audio.py --manifest data/iemocap/iemocap.jsonl \
  --labels $IEMO_L --base_feats feats/iemocap_rft_wavlm.pkl --out feats/iemocap_rft_aft.pkl \
  --model microsoft/wavlm-large --loso_session 5
train5 iemocap feats/iemocap_rft_aft.pkl aft

# MELD: fine-tuned WavLM audio -> train
[ -f feats/meld_rft_aft.pkl ] || python scripts/finetune_audio.py --manifest data/meld/meld.jsonl \
  --labels $MELD_L --base_feats feats/meld_rft_wavlm.pkl --out feats/meld_rft_aft.pkl --model microsoft/wavlm-large
train5 meld feats/meld_rft_aft.pkl aft

# DeBERTa-v3-large text with the same +-8 utterance context -> train
[ -f feats/iemocap_dft_aft.pkl ] || python scripts/finetune_text.py --manifest data/iemocap/iemocap.jsonl \
  --labels $IEMO_L --base_feats feats/iemocap_rft_aft.pkl --out feats/iemocap_dft_aft.pkl \
  --model microsoft/deberta-v3-large --loso_session 5 --freeze_layers 8
train5 iemocap feats/iemocap_dft_aft.pkl dft_aft
[ -f feats/meld_dft_aft.pkl ] || python scripts/finetune_text.py --manifest data/meld/meld.jsonl \
  --labels $MELD_L --base_feats feats/meld_rft_aft.pkl --out feats/meld_dft_aft.pkl \
  --model microsoft/deberta-v3-large --freeze_layers 8
train5 meld feats/meld_dft_aft.pkl dft_aft

wait
python scripts/summarize_runs.py "$OUT"
echo STAGE2_DONE
