#!/usr/bin/env bash
# Third audio view: frozen HuBERT-large (self-supervised only, no emotion labels), layer window chosen by
# scripts/probe_layers.py on train / valid (IEMOCAP: LOSO over sessions 1-4), appended to the multi-view inputs.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
F=feats
mkdir -p $OUT/logs
[ -f $F/meld_rft_hubert.pkl ] || python scripts/probe_layers.py --layers $F/meld_hubert_large_layers.npz \
  --data $F/meld.pkl --base_feats $F/meld_rft.pkl --out $F/meld_rft_hubert.pkl
[ -f $F/iemocap_rft_hubert.pkl ] || python scripts/probe_layers.py --layers $F/iemocap_hubert_large_layers.npz \
  --data $F/iemocap.pkl --base_feats $F/iemocap_rft.pkl --out $F/iemocap_rft_hubert.pkl
[ -f $F/meld_mtma_aux.pkl ] || python scripts/concat_modality.py --base $F/meld_mtext_wavlm_aux.pkl --mod audio \
  --add $F/meld_rft_hubert.pkl --out $F/meld_mtma_aux.pkl
[ -f $F/iemocap_ma3_cf_aux.pkl ] || python scripts/concat_modality.py --base $F/iemocap_cf_aft_aux.pkl --mod audio \
  --add $F/iemocap_rft_wavlm.pkl $F/iemocap_rft_hubert.pkl --out $F/iemocap_ma3_cf_aux.pkl
[ -f $F/iemocap4_mtma3_cf_aux.pkl ] || python scripts/concat_modality.py --base $F/iemocap4_mt_cf_aux.pkl --mod audio \
  --add $F/iemocap_rft_wavlm.pkl $F/iemocap_rft_hubert.pkl --out $F/iemocap4_mtma3_cf_aux.pkl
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
train meld $F/meld_mtma_aux.pkl mtma_graph_post_crf1_aff05sh05 --batch_size 8 --graph post --crf 1 \
  --aux_aff 0.5 --aux_shift 0.5
train iemocap $F/iemocap_ma3_cf_aux.pkl ma3_graph_prespk_crf1_aff10 --graph pre --graph_speaker --crf 1 --aux_aff 1
train iemocap $F/iemocap4_mtma3_cf_aux.pkl mt4ma3_mv_vd25_graph_prespk_crf1_aff10 --graph pre --graph_speaker \
  --crf 1 --text_views 4 --view_drop 0.25 --aux_aff 1
python scripts/summarize_runs.py $OUT | grep -E "config|ma3?_|mtma|_aff10  |aff05sh05  "
echo HUBERT_DONE
