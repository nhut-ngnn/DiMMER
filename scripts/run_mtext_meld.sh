#!/usr/bin/env bash
# Multi-view text on MELD: the text features of 4 fine-tuned encoders concatenated (scripts/concat_text.py), audio /
# visual as meld_rft_wavlm. DiMMER and the three baselines on the same features, 5 seeds each.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
F=feats/meld_mtext_wavlm.pkl
mkdir -p $OUT/logs
[ -f $F ] || python scripts/concat_text.py --inputs feats/meld_rft_wavlm.pkl feats/meld_rob0_wavlm.pkl \
  feats/meld_deb0_wavlm.pkl feats/meld_deb8_wavlm.pkl --out $F
dimmer() {  # tag extra-args...
  local tag=$1; shift
  for s in 0 1 2 3 4; do
    ls $OUT/meld_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $F --dataset meld --batch_size 8 --seed $s --tag $tag \
      --out_dir $OUT --no_last_ckpt "$@" > $OUT/logs/meld_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $tag"
}
baseline() {  # model
  for s in 0 1 2 3 4; do
    ls $OUT/meld_mt_$1_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train_baseline.py --model $1 --data $F --dataset meld --seed $s --tag mt_$1 \
      --out_dir $OUT > $OUT/logs/meld_mt_$1_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $1"
}
dimmer mt
dimmer mt_graph_post --graph post
dimmer mt_graph_post_crf1 --graph post --crf 1
for m in corect digemo m3net; do baseline $m; done
python scripts/summarize_runs.py $OUT | grep -E "config|meld:(mt|blm|base |graph_post)"
echo MTEXT_DONE
