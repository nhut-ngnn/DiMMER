#!/usr/bin/env bash
# Multi-view audio on IEMOCAP: cross-fitted fine-tuned WavLM (cf_aft) + frozen WavLM-large layers 12-19 (no label
# exposure), concatenated (scripts/concat_modality.py); DiMMER best settings + the baselines on the same features.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
mkdir -p $OUT/logs
F=feats
[ -f $F/iemocap_ma_cf_aux.pkl ] || python scripts/concat_modality.py --base $F/iemocap_cf_aft_aux.pkl --mod audio \
  --add $F/iemocap_rft_wavlm.pkl --out $F/iemocap_ma_cf_aux.pkl
[ -f $F/iemocap4_mtma_cf_aux.pkl ] || python scripts/concat_modality.py --base $F/iemocap4_mt_cf_aux.pkl --mod audio \
  --add $F/iemocap_rft_wavlm.pkl --out $F/iemocap4_mtma_cf_aux.pkl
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
train iemocap $F/iemocap_ma_cf_aux.pkl ma_graph_prespk_crf1_aff10 --graph pre --graph_speaker --crf 1 --aux_aff 1
train iemocap $F/iemocap4_mtma_cf_aux.pkl mt4ma_mv_vd25_graph_prespk_crf1_aff10 --graph pre --graph_speaker --crf 1 \
  --text_views 4 --view_drop 0.25 --aux_aff 1
python scripts/summarize_runs.py $OUT | grep -E "config|ma_|_aff10  "
echo MA_DONE
