#!/usr/bin/env bash
# CORECT / M3NET / DiGemo on IEMOCAP 4-class (standard protocol), same features and split as DiMMER, 5 seeds.
#   bash scripts/run_baselines4.sh ; python scripts/summarize_runs.py runs/upgrade
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
mkdir -p "$OUT/logs"
for f in rft_aft rft_wavlm; do
  for m in corect m3net digemo; do
    tag=bl4_${m}_$f
    for s in $SEEDS; do
      ls "$OUT"/iemocap_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
      OMP_NUM_THREADS=2 python scripts/train_baseline.py --model $m --data feats/iemocap4_$f.pkl --dataset iemocap \
        --seed $s --tag $tag --out_dir "$OUT" > "$OUT/logs/iemocap_${tag}_seed$s.log" 2>&1 &
    done
    wait
    echo "TRAIN_DONE $tag"
  done
done
python scripts/summarize_runs.py "$OUT"
echo BL4_DONE
