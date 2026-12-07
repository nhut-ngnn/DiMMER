#!/usr/bin/env bash
# DiMMER + multimodal relational graph on MELD (same setting as the 'base' runs: meld_rft_wavlm, batch 8), 5 seeds.
#   bash scripts/run_graph_meld.sh ; python scripts/summarize_runs.py runs/upgrade
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
mkdir -p "$OUT/logs"
train() {  # data tag extra-args...
  local data=$1 tag=$2; shift 2
  for s in $SEEDS; do
    ls "$OUT"/meld_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset meld --batch_size 8 --seed $s --tag $tag \
      --out_dir $OUT --no_last_ckpt "$@" > $OUT/logs/meld_${tag}_seed$s.log 2>&1 &
  done
  wait
  echo "TRAIN_DONE $tag"
}
W=feats/meld_rft_wavlm.pkl
train $W graph_prespk --graph pre --graph_speaker
train $W graph_pre --graph pre
train $W graph_post --graph post
train $W graph_postspk --graph post --graph_speaker
train $W graph_prespk_ed25 --graph pre --graph_speaker --graph_edge_drop 0.25
train feats/meld_rft_aft.pkl aft
train feats/meld_rft_aft.pkl aft_graph_prespk --graph pre --graph_speaker
python scripts/summarize_runs.py $OUT | grep -E "config|meld:(base |opt |aft|graph)"
echo MELDG_DONE
