#!/usr/bin/env bash
# Speaker-aware CRF (dimmer/crf.py) on top of the best DiMMER settings, 5 seeds each.
#   bash scripts/run_crf.sh ; python scripts/summarize_runs.py runs/upgrade | grep crf
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
mkdir -p "$OUT/logs"
train() {  # dataset data tag extra-args...
  local ds=$1 data=$2 tag=$3; shift 3
  for s in $SEEDS; do
    ls "$OUT"/${ds}_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset $ds --seed $s --tag $tag --out_dir $OUT \
      --no_last_ckpt "$@" > $OUT/logs/${ds}_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $ds $tag"
}
I4=feats/iemocap4_cf_aft.pkl; I6=feats/iemocap_cf_aft.pkl; M=feats/meld_rft_wavlm.pkl
train iemocap $I6 cf_aft_graph_prespk_crf1 --graph pre --graph_speaker --crf 1
train iemocap $I4 iemo4_cf_aft_graph_prespk_crf1 --graph pre --graph_speaker --crf 1
train iemocap $I6 cf_aft_graph_prespk_sc03ed25_crf1 --graph pre --graph_speaker --supcon 0.3 --graph_edge_drop 0.25 --crf 1
train iemocap $I4 iemo4_cf_aft_graph_prespk_sc03_crf1 --graph pre --graph_speaker --supcon 0.3 --crf 1
train meld $M base_crf1 --batch_size 8 --crf 1
train meld $M graph_post_crf1 --batch_size 8 --graph post --crf 1
train iemocap $I6 cf_aft_crf1 --crf 1
train iemocap $I4 iemo4_cf_aft_crf1 --crf 1
python scripts/summarize_runs.py $OUT | grep -E "config|crf|graph_prespk(_sc03ed25|_sc03)?  |meld:(base|graph_post) |cf_aft  "
echo CRF_DONE
