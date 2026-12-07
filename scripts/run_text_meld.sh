#!/usr/bin/env bash
# Stronger MELD text encoders (RoBERTa-large fully fine-tuned; DeBERTa-v3-large with 8 frozen / no frozen layers),
# each followed by DiMMER (base and graph-post settings, 5 seeds). Audio / visual as in meld_rft_wavlm.
#   bash scripts/run_text_meld.sh ; python scripts/summarize_runs.py runs/upgrade
set -uo pipefail
cd "$(dirname "$0")/.."
L=neutral,surprise,fear,sadness,joy,disgust,anger
BASE=feats/meld_rft_wavlm.pkl
OUT=runs/upgrade
mkdir -p $OUT/logs
train() {  # data tag extra-args...
  local data=$1 tag=$2; shift 2
  for s in 0 1 2 3 4; do
    ls $OUT/meld_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset meld --batch_size 8 --seed $s --tag $tag \
      --out_dir $OUT --no_last_ckpt "$@" > $OUT/logs/meld_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $tag"
}
for spec in "rob0 roberta-large 0" "deb8 microsoft/deberta-v3-large 8" "deb0 microsoft/deberta-v3-large 0"; do
  set -- $spec
  f=feats/meld_${1}_wavlm.pkl
  [ -f $f ] || python scripts/finetune_text.py --manifest data/meld/meld.jsonl --labels $L --base_feats $BASE \
    --out $f --model $2 --freeze_layers $3 || { echo "ENCODER_FAILED $1"; continue; }
  echo "ENCODER_DONE $1"
  train $f t$1
  train $f t${1}_graph_post --graph post
done
python scripts/summarize_runs.py $OUT | grep -E "config|meld:(base |graph_post |t)"
echo TEXTMELD_DONE
