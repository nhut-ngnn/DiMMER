#!/usr/bin/env bash
# Cross-fitted ensemble distillation. Teachers: the best setting of each benchmark trained on 4/5 of the training
# dialogues (5 folds x 3 seeds, runs/oof), each predicting its held-out fold (oof.npz); valid / test never involved
# beyond the usual epoch selection. Students: the same setting + tau^2 KL(mean teacher || student), 5 seeds.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/upgrade
TOUT=runs/oof
mkdir -p $OUT/logs $TOUT/logs
PAR=${PAR:-5}
run() {  # out ds data tag seed extra...
  local out=$1 ds=$2 data=$3 tag=$4 s=$5; shift 5
  ls $out/${ds}_${tag}_seed${s}_*/summary.json >/dev/null 2>&1 && return
  OMP_NUM_THREADS=2 python scripts/train.py --data $data --dataset $ds --seed $s --tag $tag --out_dir $out \
    --no_last_ckpt "$@" > $out/logs/${ds}_${tag}_seed$s.log 2>&1 &
  while [ $(jobs -r | wc -l) -ge $PAR ]; do sleep 5; done
}
bench() {  # name ds data extra...
  local name=$1 ds=$2 data=$3; shift 3
  for s in 0 1 2; do for k in 1 2 3 4 5; do run $TOUT $ds $data oof${name}_k$k $s --oof_fold $k/5 "$@"; done; done
  wait
  echo "TEACHERS_DONE $name $(ls $TOUT/${ds}_oof${name}_k*/oof.npz | wc -l)"
  for v in "kd1:--distill_beta 1" "kd3:--distill_beta 3"; do
    for s in 0 1 2 3 4; do
      run $OUT $ds $data ${STUDENT[$name]}_${v%%:*} $s "$@" ${v#*:} --distill_tau 2 --distill "$TOUT/${ds}_oof${name}_k*"
    done
    wait
    echo "TRAIN_DONE ${STUDENT[$name]}_${v%%:*}"
  done
}
declare -A STUDENT=([6]=cf_aft_graph_prespk_crf1_aff10 [4]=mt4_mv_vd25_graph_prespk_crf1_aff10
                    [m]=mt_graph_post_crf1_aff05sh05)
bench 6 iemocap feats/iemocap_cf_aft_aux.pkl --graph pre --graph_speaker --crf 1 --aux_aff 1
bench 4 iemocap feats/iemocap4_mt_cf_aux.pkl --graph pre --graph_speaker --crf 1 --text_views 4 --view_drop 0.25 --aux_aff 1
bench m meld feats/meld_mtext_wavlm_aux.pkl --batch_size 8 --graph post --crf 1 --aux_aff 0.5 --aux_shift 0.5
python scripts/summarize_runs.py $OUT | grep -E "config|_kd[13]|cf_aft_graph_prespk_crf1_aff10 |mt4_mv_vd25_graph_prespk_crf1_aff10 |mt_graph_post_crf1_aff05sh05 "
echo DISTILL_DONE
