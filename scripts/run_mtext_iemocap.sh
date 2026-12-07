#!/usr/bin/env bash
# Multi-view text on IEMOCAP with encoder cross-fitting: 3 more text encoders (RoBERTa-large full fine-tuning,
# DeBERTa-v3-large full, DeBERTa-v3-large 8 frozen layers), each cross-fitted like run_crossfit_enc.sh
# (sessions 1-4 from the fold-k encoder fine-tuned on the other three; session 5 from the encoder fine-tuned on
# sessions 1-4), concatenated with the cross-fitted text of iemocap_cf_aft (audio / visual from iemocap_cf_aft).
set -uo pipefail
cd "$(dirname "$0")/.."
L=hap,sad,neu,ang,exc,fru
FULL=feats/iemocap_rft_aft.pkl
S14=feats/iemocap_rft_aft6_s1-4.pkl
MAN=data/iemocap/iemocap_s1-4.jsonl
mkdir -p feats/cf
VIEWS=""
for spec in "rob0 roberta-large 0" "deb8 microsoft/deberta-v3-large 8" "deb0 microsoft/deberta-v3-large 0"; do
  set -- $spec
  ok=1
  [ -f feats/cf/${1}_full.pkl ] || python scripts/finetune_text.py --manifest data/iemocap/iemocap.jsonl --labels $L \
    --base_feats $FULL --out feats/cf/${1}_full.pkl --model $2 --freeze_layers $3 --loso_session 5 || ok=0
  for k in 1 2 3 4; do
    [ -f feats/cf/${1}_k$k.pkl ] || python scripts/finetune_text.py --manifest $MAN --labels $L --base_feats $S14 \
      --out feats/cf/${1}_k$k.pkl --model $2 --freeze_layers $3 --loso_session $k || ok=0
  done
  [ $ok = 1 ] || { echo "ENCODER_FAILED $1"; continue; }
  [ -f feats/cf/iemocap_${1}_cf.pkl ] || python scripts/assemble_crossfit_feats.py --full feats/cf/${1}_full.pkl \
    --text "feats/cf/${1}_k{k}.pkl" --out feats/cf/iemocap_${1}_cf.pkl
  VIEWS="$VIEWS feats/cf/iemocap_${1}_cf.pkl"
  echo "ENCODER_DONE $1"
done
python scripts/concat_text.py --inputs feats/iemocap_cf_aft.pkl $VIEWS --out feats/iemocap_mt_cf.pkl
python scripts/make_iemocap4.py feats/iemocap_mt_cf.pkl feats/iemocap4_mt_cf.pkl
echo MTFEATS_DONE
