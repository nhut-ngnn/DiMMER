#!/usr/bin/env bash
# Dynamic (content-dependent) CRF transitions (--crf_dyn, dimmer/crf.py) on the best setting of each benchmark,
# with and without cross-fitted distillation (teachers in runs/oof), 5 seeds each.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
TOUT=runs/oof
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
train $I6 cf_aft_graph_prespk_crf1_aff10_dyn $B6 --crf_dyn
train $I4 mt4_mv_vd25_graph_prespk_crf1_aff10_dyn $B4 --crf_dyn
train $M mt_graph_post_crf1_aff05sh05_dyn $BM --crf_dyn
train $I6 cf_aft_graph_prespk_crf1_aff10_kd1_dyn $B6 --crf_dyn --distill_tau 2 --distill_beta 1 \
  --distill "$TOUT/iemocap_oof6_k*"
python scripts/summarize_runs.py $OUT | grep -E "config|_dyn|_aff10  |_aff10_kd1  |aff05sh05  "
echo DYN_DONE
