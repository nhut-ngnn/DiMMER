#!/usr/bin/env bash
# Baselines on the cross-fitted IEMOCAP features again, now saving best_probs.npz (for scripts/ensemble_seeds.py).
# Two runs at a time (M3NET alone: GPU memory).
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
mkdir -p $OUT/logs
run() { local m=$1 nc=$2 s=$3 data=feats/iemocap${2}_cf_aft.pkl tag=blp${2:-6}_${1}_cf_aft
  ls $OUT/iemocap_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && return
  OMP_NUM_THREADS=2 python scripts/train_baseline.py --model $m --data $data --dataset iemocap --seed $s --tag $tag \
    --out_dir $OUT > $OUT/logs/iemocap_${tag}_seed$s.log 2>&1; }
for nc in 4 ""; do
  for m in corect digemo; do
    for s in 0 2 4; do run $m "$nc" $s & [ $s -lt 4 ] && run $m "$nc" $((s + 1)) & wait; done
    echo "TRAIN_DONE $m $nc"
  done
  for s in 0 1 2 3 4; do run m3net "$nc" $s; done; echo "TRAIN_DONE m3net $nc"
done
echo BLP_DONE
