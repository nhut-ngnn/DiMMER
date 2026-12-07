#!/usr/bin/env bash
# Gated multi-view text (dimmer/views.py) on MELD multi-view features, 5 seeds each. Compare with meld_mt* (concat).
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
F=feats/meld_mtext_wavlm.pkl
PAR=${PAR:-5}
mkdir -p $OUT/logs
dimmer() {  # tag extra-args...
  local tag=$1; shift
  for s in 0 1 2 3 4; do
    ls $OUT/meld_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 python scripts/train.py --data $F \
      --dataset meld --batch_size 8 --seed $s --tag $tag --out_dir $OUT --no_last_ckpt --text_views 4 "$@" \
      > $OUT/logs/meld_${tag}_seed$s.log 2>&1 &
    while [ $(jobs -r | wc -l) -ge $PAR ]; do sleep 5; done
  done
  wait
  echo "TRAIN_DONE $tag"
}
dimmer mv
dimmer mv_vd25 --view_drop 0.25
dimmer mv_vd25_graph_post_crf1 --view_drop 0.25 --graph post --crf 1
dimmer mv_vd50 --view_drop 0.5
python scripts/summarize_runs.py $OUT | grep -E "config|meld:(mt|mv)"
echo VIEWS_DONE
