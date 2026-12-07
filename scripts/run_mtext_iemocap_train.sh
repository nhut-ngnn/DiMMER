#!/usr/bin/env bash
# DiMMER (concat / gated multi-view text) and the baselines on the cross-fitted multi-view IEMOCAP features
# (scripts/run_mtext_iemocap.sh), 6 and 4 classes, 5 seeds each.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
mkdir -p $OUT/logs
until grep -q MTFEATS_DONE /workspace/mti.log 2>/dev/null; do sleep 60; done
V=$(python -c "import pickle;print(pickle.load(open('feats/iemocap_mt_cf.pkl','rb'))['dims']['text']//1024)")
echo "text views: $V"
dimmer() {  # data tag extra-args...
  local data=$1 tag=$2; shift 2
  for s in 0 1 2 3 4; do
    ls $OUT/iemocap_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset iemocap --seed $s --tag $tag --out_dir $OUT \
      --no_last_ckpt "$@" > $OUT/logs/iemocap_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $tag"
}
baseline() {  # data tag model
  for s in 0 1 2 3 4; do
    ls $OUT/iemocap_$2_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train_baseline.py --model $3 --data $1 --dataset iemocap --seed $s --tag $2 \
      --out_dir $OUT > $OUT/logs/iemocap_$2_seed$s.log 2>&1 &
    [ $3 = m3net ] && wait
  done
  wait
  echo "TRAIN_DONE $2"
}
for spec in "feats/iemocap_mt_cf.pkl mt6" "feats/iemocap4_mt_cf.pkl mt4"; do
  set -- $spec
  dimmer $1 ${2}_graph_prespk_crf1 --graph pre --graph_speaker --crf 1
  dimmer $1 ${2}_mv_vd25_graph_prespk_crf1 --graph pre --graph_speaker --crf 1 --text_views $V --view_drop 0.25
  dimmer $1 ${2}_graph_prespk --graph pre --graph_speaker
  dimmer $1 ${2}_mv_vd25_graph_prespk --graph pre --graph_speaker --text_views $V --view_drop 0.25
done
for spec in "feats/iemocap_mt_cf.pkl mt6" "feats/iemocap4_mt_cf.pkl mt4"; do
  set -- $spec
  for m in corect digemo m3net; do baseline $1 ${2}_bl_$m $m; done
done
python scripts/summarize_runs.py $OUT | grep -E "config|iemocap:mt"
echo MTI_TRAIN_DONE
