#!/usr/bin/env bash
# IEMOCAP 4-class (ang / hap+exc / neu / sad), LOSO test = session 5, 5 seeds per config.
#   bash scripts/run_iemocap4.sh ; python scripts/summarize_runs.py runs/upgrade
# Tags: iemo4_<feats>      = standard protocol (fru utterances removed)
#       iemo4ctx_<feats>   = fru utterances kept as unlabelled context
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
SEEDS="${SEEDS:-0 1 2 3 4}"
CFG="${CFG:-}"
mkdir -p "$OUT/logs"
for f in rft_wavlm rft_aft; do
  [ -f feats/iemocap_$f.pkl ] || continue
  [ -f feats/iemocap4_$f.pkl ] || python scripts/make_iemocap4.py feats/iemocap_$f.pkl feats/iemocap4_$f.pkl
  [ -f feats/iemocap4ctx_$f.pkl ] || python scripts/make_iemocap4.py feats/iemocap_$f.pkl feats/iemocap4ctx_$f.pkl --keep_context
  for v in iemocap4 iemocap4ctx; do
    tag=${v#iemocap}; tag=iemo${tag}_$f
    for s in $SEEDS; do
      ls "$OUT"/iemocap_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
      OMP_NUM_THREADS=2 python scripts/train.py --data feats/${v}_$f.pkl --dataset iemocap --seed $s --tag $tag \
        --out_dir "$OUT" $CFG > "$OUT/logs/iemocap_${tag}_seed$s.log" 2>&1 &
    done
    wait
    echo "TRAIN_DONE $tag"
  done
done
python scripts/summarize_runs.py "$OUT"
echo IEMO4_DONE
