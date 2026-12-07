#!/usr/bin/env bash
# OGM-GE / R-Drop / SupCon / SAM (dimmer/regularizers.py), 5 seeds each.
#   bash scripts/run_regs.sh iemocap   # on top of DiMMER + speaker-split graph, cross-fitted features, 4 and 6 class
#   bash scripts/run_regs.sh iemocap combo   # combinations of the ones that helped
#   bash scripts/run_regs.sh meld      # on top of the MELD base setting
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
VARIANTS=("ogm03:--ogm 0.3" "ogm08:--ogm 0.8" "rd1:--rdrop 1" "rd3:--rdrop 3" "sc01:--supcon 0.1" "sc03:--supcon 0.3"
          "sam05:--sam 0.05")
[ "${2:-}" = combo ] && VARIANTS=("sc01sam:--supcon 0.1 --sam 0.05" "sc03sam:--supcon 0.3 --sam 0.05"
                                  "sc03ed25:--supcon 0.3 --graph_edge_drop 0.25" "sc03rd1:--supcon 0.3 --rdrop 1")
for v in "${VARIANTS[@]}"; do
  name=${v%%:*}; extra=${v#*:}
  if [ "$1" = iemocap ]; then
    train iemocap feats/iemocap4_cf_aft.pkl iemo4_cf_aft_graph_prespk_$name --graph pre --graph_speaker $extra
    train iemocap feats/iemocap_cf_aft.pkl cf_aft_graph_prespk_$name --graph pre --graph_speaker $extra
  else
    train meld feats/meld_rft_wavlm.pkl base_$name --batch_size 8 $extra
  fi
done
python scripts/summarize_runs.py $OUT | grep -E "config|graph_prespk|meld:base"
echo "REGS_DONE $1 ${2:-}"
