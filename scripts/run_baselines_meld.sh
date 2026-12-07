#!/usr/bin/env bash
# CORECT / DiGemo / M3NET on MELD with DiMMER's MELD features (meld_rft_wavlm: same as DiMMER 'base'), 5 seeds.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
mkdir -p $OUT/logs
for m in corect digemo m3net; do
  for s in 0 1 2 3 4; do
    ls $OUT/meld_blm_${m}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train_baseline.py --model $m --data feats/meld_rft_wavlm.pkl --dataset meld \
      --seed $s --tag blm_$m --out_dir $OUT > $OUT/logs/meld_blm_${m}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $m"
done
python scripts/summarize_runs.py $OUT | grep -E "config|blm|meld:(base|graph_post)"
echo BLM_DONE
