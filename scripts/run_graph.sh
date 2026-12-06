#!/usr/bin/env bash
# DiMMER + multimodal relational graph (dimmer/graph.py) on the cross-fitted IEMOCAP features, 5 seeds.
#   bash scripts/run_graph.sh ; python scripts/summarize_runs.py runs/upgrade
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
mkdir -p "$OUT/logs"
train() {  # data tag extra-args...
  local data=$1 tag=$2; shift 2
  for s in $SEEDS; do
    ls "$OUT"/iemocap_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset iemocap --seed $s --tag $tag --out_dir $OUT "$@" \
      > $OUT/logs/iemocap_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $tag"
}
for g in pre post; do
  train feats/iemocap4_cf_aft.pkl iemo4_cf_aft_graph_$g --graph $g
  train feats/iemocap_cf_aft.pkl cf_aft_graph_$g --graph $g
done
train feats/iemocap4_cf_aft.pkl iemo4_cf_aft_graph_prespk --graph pre --graph_speaker
train feats/iemocap_cf_aft.pkl cf_aft_graph_prespk --graph pre --graph_speaker
train feats/iemocap4_cf_aft.pkl iemo4_cf_aft_graph_postspk --graph post --graph_speaker
train feats/iemocap_cf_aft.pkl cf_aft_graph_postspk --graph post --graph_speaker
python scripts/summarize_runs.py $OUT | grep -E "config|cf_aft"
echo GRAPH_DONE
