#!/usr/bin/env bash
# Encoder cross-fitting on IEMOCAP (6-class labels, like the original encoders), then DiMMER on the honest features.
#   bash scripts/run_crossfit_enc.sh ; python scripts/summarize_runs.py runs/upgrade
set -euo pipefail
cd "$(dirname "$0")/.."
L=hap,sad,neu,ang,exc,fru
FULL=feats/iemocap_rft_aft.pkl
S14=feats/iemocap_rft_aft6_s1-4.pkl
MAN=data/iemocap/iemocap_s1-4.jsonl
mkdir -p feats/cf
[ -f $MAN ] || grep -v '"dialogue_id": "Ses05' data/iemocap/iemocap.jsonl > $MAN
[ -f $S14 ] || python scripts/crossfit_dimmer.py prep --data $FULL --out $S14
for k in 1 2 3 4; do   # fold k: encoders fine-tuned on the other three of sessions 1-4 (session 5 never seen)
  [ -f feats/cf/text_k$k.pkl ] || python scripts/finetune_text.py --manifest $MAN --labels $L --base_feats $S14 \
    --out feats/cf/text_k$k.pkl --model roberta-large --loso_session $k --freeze_layers 8
  [ -f feats/cf/audio_k$k.pkl ] || python scripts/finetune_audio.py --manifest $MAN --labels $L --base_feats $S14 \
    --out feats/cf/audio_k$k.pkl --model microsoft/wavlm-large --loso_session $k
  echo "FOLD_DONE $k"
done
[ -f feats/iemocap_cf_aft.pkl ] || python scripts/assemble_crossfit_feats.py --full $FULL \
  --text 'feats/cf/text_k{k}.pkl' --audio 'feats/cf/audio_k{k}.pkl' --out feats/iemocap_cf_aft.pkl
[ -f feats/iemocap4_cf_aft.pkl ] || python scripts/make_iemocap4.py feats/iemocap_cf_aft.pkl feats/iemocap4_cf_aft.pkl
OUT=runs/upgrade
for spec in "feats/iemocap_cf_aft.pkl cf_aft" "feats/iemocap4_cf_aft.pkl iemo4_cf_aft"; do
  set -- $spec
  for s in 0 1 2 3 4; do
    ls $OUT/iemocap_${2}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $1 --dataset iemocap --seed $s --tag $2 --out_dir $OUT \
      > $OUT/logs/iemocap_${2}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $2"
done
python scripts/summarize_runs.py $OUT | grep -E "config|iemocap:(aft|cf_aft|iemo4_rft_aft|iemo4_cf_aft) "
echo CFENC_DONE
