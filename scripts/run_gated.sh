#!/usr/bin/env bash
# Gated fusion (--fusion gated / gated_moe) vs the paper's sum fusion, 5 seeds, on the features of each benchmark.
#   bash scripts/run_gated.sh ; python scripts/summarize_runs.py runs/upgrade
# Reference rows (sum fusion, same features): iemocap:aft, iemocap:iemo4_rft_aft, meld:base
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
mkdir -p "$OUT/logs"
run5() {  # run5 <dataset> <features> <tag> [train.py args]
  local ds=$1 data=$2 tag=$3; shift 3
  for s in $SEEDS; do
    ls "$OUT"/${ds}_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data "$data" --dataset $ds --seed $s --tag $tag --out_dir "$OUT" "$@" \
      > "$OUT/logs/${ds}_${tag}_seed$s.log" 2>&1 &
  done
  wait
  echo "TRAIN_DONE $ds $tag"
}
for fu in gated gated_moe; do
  run5 iemocap feats/iemocap4_rft_aft.pkl  iemo4_rft_aft_$fu --fusion $fu
  run5 iemocap feats/iemocap_rft_aft.pkl   aft_$fu           --fusion $fu
  run5 meld    feats/meld_rft_wavlm.pkl    base_$fu          --fusion $fu
done
python scripts/summarize_runs.py "$OUT"
echo GATED_DONE
