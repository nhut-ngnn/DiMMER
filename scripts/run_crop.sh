#!/usr/bin/env bash
# Sub-dialogue crop augmentation (--crop p --crop_min f, dimmer/data.py) on the best setting of each benchmark.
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
B6="--graph pre --graph_speaker --crf 1 --aux_aff 1"
B4="--graph pre --graph_speaker --crf 1 --text_views 4 --view_drop 0.25 --aux_aff 1"
BM="--batch_size 8 --graph post --crf 1 --aux_aff 0.5 --aux_shift 0.5"
for v in "c05:--crop 0.5 --crop_min 0.5" "c10:--crop 1 --crop_min 0.3"; do
  n=${v%%:*}; x=${v#*:}
  train $I6 cf_aft_graph_prespk_crf1_aff10_$n $B6 $x
  train $I4 mt4_mv_vd25_graph_prespk_crf1_aff10_$n $B4 $x
done
train $M mt_graph_post_crf1_aff05sh05_c05 $BM --crop 0.5 --crop_min 0.5
python scripts/summarize_runs.py $OUT | grep -E "config|_c05|_c10|_aff10  |aff05sh05  "
echo CROP_DONE
