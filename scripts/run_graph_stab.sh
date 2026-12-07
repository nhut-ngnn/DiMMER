#!/usr/bin/env bash
# (2) stabilising the speaker-split graph (DropEdge, graph dropout, EMA) on the cross-fitted features, 5 seeds;
# (1) CORECT / DiGemo / M3NET on IEMOCAP 6-class, cross-fitted features (M3NET one seed at a time: GPU memory).
#   bash scripts/run_graph_stab.sh ; python scripts/summarize_runs.py runs/upgrade
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
mkdir -p "$OUT/logs"
train() {  # data tag extra-args...
  local data=$1 tag=$2; shift 2
  for s in $SEEDS; do
    ls "$OUT"/iemocap_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset iemocap --seed $s --tag $tag --out_dir $OUT \
      --graph pre --graph_speaker --no_last_ckpt "$@" > $OUT/logs/iemocap_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $tag"
}
for v in "ed10:--graph_edge_drop 0.1" "ed25:--graph_edge_drop 0.25" "gd70:--graph_dropout 0.7" "ema:--ema 0.99" \
         "ed10ema:--graph_edge_drop 0.1 --ema 0.99"; do
  name=${v%%:*}; extra=${v#*:}
  train feats/iemocap4_cf_aft.pkl iemo4_cf_aft_graph_prespk_$name $extra
  train feats/iemocap_cf_aft.pkl cf_aft_graph_prespk_$name $extra
done
bl() {  # model seed
  local tag=bl6_$1_cf_aft
  ls "$OUT"/iemocap_${tag}_seed$2_*/summary.json >/dev/null 2>&1 && return
  OMP_NUM_THREADS=2 python scripts/train_baseline.py --model $1 --data feats/iemocap_cf_aft.pkl --dataset iemocap \
    --seed $2 --tag $tag --out_dir $OUT > $OUT/logs/iemocap_${tag}_seed$2.log 2>&1
}
for m in digemo corect; do for s in $SEEDS; do bl $m $s & done; wait; echo "TRAIN_DONE bl6_$m"; done
for s in $SEEDS; do bl m3net $s; done; echo "TRAIN_DONE bl6_m3net"
python scripts/summarize_runs.py $OUT | grep -E "config|cf_aft"
echo STAB_DONE
