#!/usr/bin/env bash
# Auxiliary objectives (dimmer/aux.py): affect multi-task (IEMOCAP VAD CCC / MELD sentiment) and emotion shift, on
# top of the best setting of each benchmark, 5 seeds each.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
mkdir -p $OUT/logs
train() {  # dataset data tag extra-args...
  local ds=$1 data=$2 tag=$3; shift 3
  for s in 0 1 2 3 4; do
    ls $OUT/${ds}_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset $ds --seed $s --tag $tag --out_dir $OUT \
      --no_last_ckpt "$@" > $OUT/logs/${ds}_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $ds $tag"
}
I6="iemocap feats/iemocap_cf_aft_aux.pkl"
I4="iemocap feats/iemocap4_mt_cf_aux.pkl"
M="meld feats/meld_mtext_wavlm_aux.pkl"
B6="--graph pre --graph_speaker --crf 1"
B4="--graph pre --graph_speaker --crf 1 --text_views 4 --view_drop 0.25"
BM="--batch_size 8 --graph post --crf 1"
for v in "aff05:--aux_aff 0.5" "sh05:--aux_shift 0.5" "aff05sh05:--aux_aff 0.5 --aux_shift 0.5" "aff10:--aux_aff 1"; do
  name=${v%%:*}; extra=${v#*:}
  train $I6 cf_aft_graph_prespk_crf1_$name $B6 $extra
  train $I4 mt4_mv_vd25_graph_prespk_crf1_$name $B4 $extra
done
for v in "aff05:--aux_aff 0.5" "sh05:--aux_shift 0.5" "aff05sh05:--aux_aff 0.5 --aux_shift 0.5"; do
  name=${v%%:*}; extra=${v#*:}
  train $M mt_graph_post_crf1_$name $BM $extra
done
python scripts/summarize_runs.py $OUT | grep -E "config|_(aff|sh)[0-9]|cf_aft_graph_prespk_crf1  |mt4_mv_vd25_graph_prespk_crf1  |meld:mt_graph_post_crf1  "
echo AUX_DONE
