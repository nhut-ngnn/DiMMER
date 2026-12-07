#!/usr/bin/env bash
# Text-encoder cross-fitting on MELD (scripts/crossfit_meld.py), then DiMMER (+ graph) on the cross-fitted features.
#   bash scripts/run_crossfit_meld.sh ; python scripts/summarize_runs.py runs/upgrade
set -euo pipefail
cd "$(dirname "$0")/.."
L=neutral,surprise,fear,sadness,joy,disgust,anger
FULL=feats/meld_rft_wavlm.pkl
K=4
mkdir -p feats/cf_meld
[ -f data/meld/cf/folds.json ] || python scripts/crossfit_meld.py folds --manifest data/meld/meld.jsonl --k $K --out_dir data/meld/cf
for k in $(seq 1 $K); do   # same hyper-parameters as the full MELD text encoder
  [ -f feats/cf_meld/text_k$k.pkl ] || python scripts/finetune_text.py --manifest data/meld/cf/meld_k$k.jsonl --labels $L \
    --base_feats $FULL --out feats/cf_meld/text_k$k.pkl --model roberta-large --freeze_layers 8
  echo "FOLD_DONE $k"
done
[ -f feats/meld_cf_wavlm.pkl ] || python scripts/crossfit_meld.py assemble --full $FULL --folds data/meld/cf/folds.json \
  --text 'feats/cf_meld/text_k{k}.pkl' --out feats/meld_cf_wavlm.pkl
OUT=runs/upgrade
mkdir -p $OUT/logs
train() {  # tag extra-args...
  local tag=$1; shift
  for s in 0 1 2 3 4; do
    ls $OUT/meld_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data feats/meld_cf_wavlm.pkl --dataset meld --batch_size 8 --seed $s \
      --tag $tag --out_dir $OUT --no_last_ckpt "$@" > $OUT/logs/meld_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $tag"
}
set +e
train cf
train cf_graph_post --graph post
train cf_graph_prespk --graph pre --graph_speaker
python scripts/summarize_runs.py $OUT | grep -E "config|meld:(base |cf|graph_post )"
echo CFMELD_DONE
