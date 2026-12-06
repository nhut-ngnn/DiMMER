#!/usr/bin/env bash
# Upgrade experiments (branch linh_dev). Each config runs 5 seeds; compare with
#   python scripts/summarize_runs.py runs/upgrade
#
# Stage 1 (train only, existing features)  : bash scripts/run_upgrade.sh train
# Stage 2 (stronger features, then retrain): bash scripts/run_upgrade.sh feats && bash scripts/run_upgrade.sh train_newfeats
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS="${SEEDS:-0 1 2 3 4}"
OUT=runs/upgrade
IEMO=${IEMO:-feats/iemocap_rft_wavlm.pkl}
MELD=${MELD:-feats/meld_rft_wavlm.pkl}
GPU_FLAGS="${GPU_FLAGS:-}"
DATASETS="${DATASETS:-iemocap meld}"    # e.g. DATASETS=meld

PAR="${PAR:-1}"     # seeds trained at the same time (the model is small: PAR=5 fits one 24 GB GPU)
run() {  # run <dataset> <features> <tag> [extra train.py args...]
  local ds=$1 data=$2 tag=$3; shift 3
  mkdir -p "$OUT/logs"
  local n=0
  for s in $SEEDS; do
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} python scripts/train.py --data "$data" --dataset "$ds" --seed "$s" \
      --tag "$tag" --out_dir "$OUT" $GPU_FLAGS "$@" > "$OUT/logs/${ds}_${tag}_seed$s.log" 2>&1 &
    n=$((n + 1))
    if [ $n -ge "$PAR" ]; then wait -n || true; n=$((n - 1)); fi
  done
  wait || true
  echo "done $ds $tag: $(ls -d $OUT/${ds}_${tag}_seed* 2>/dev/null | wc -l) runs"
}

UP="--sched cosine --warmup_epochs 2 --ema 0.99"          # optimisation: cosine + warm-up + EMA weights
case "${1:-train}" in
  train)
    for ds in $DATASETS; do
      data=$([ $ds = iemocap ] && echo "$IEMO" || echo "$MELD")
      run $ds "$data" base                                                     # paper setting (reference)
      run $ds "$data" opt     $UP
      run $ds "$data" kl      $UP --kl_mode fused_teacher
      run $ds "$data" la      $UP --kl_mode fused_teacher --logit_adjust 0.5
      run $ds "$data" la_md   $UP --kl_mode fused_teacher --logit_adjust 0.5 --modality_dropout 0.2
      run $ds "$data" la_wd   $UP --kl_mode fused_teacher --logit_adjust 0.5 --optimizer adamw --weight_decay 0.01
    done
    # MELD: the paper lr (5e-6, constant) barely moves the model away from the text branch (std 0.06)
    if [[ " $DATASETS " == *" meld "* ]]; then
      for lr in 3e-5 1e-4; do
        run meld "$MELD" "lr$lr" $UP --kl_mode fused_teacher --logit_adjust 0.5 --lr $lr
      done
    fi
    ;;
  feats)
    # 1) fine-tuned WavLM-large (LOSO on IEMOCAP: test session 5 never seen), replaces the frozen layer mean
    python scripts/finetune_audio.py --manifest data/iemocap/iemocap.jsonl --labels hap,sad,neu,ang,exc,fru \
      --base_feats "$IEMO" --out feats/iemocap_rft_aft.pkl --model microsoft/wavlm-large --loso_session 5
    python scripts/finetune_audio.py --manifest data/meld/meld.jsonl \
      --labels neutral,surprise,fear,sadness,joy,disgust,anger \
      --base_feats "$MELD" --out feats/meld_rft_aft.pkl --model microsoft/wavlm-large
    # 2) stronger text encoder with the same dialogue context (compare against RoBERTa-large text-only first)
    python scripts/finetune_text.py --manifest data/iemocap/iemocap.jsonl --labels hap,sad,neu,ang,exc,fru \
      --base_feats feats/iemocap_rft_aft.pkl --out feats/iemocap_dft_aft.pkl \
      --model microsoft/deberta-v3-large --loso_session 5 --freeze_layers 8
    python scripts/finetune_text.py --manifest data/meld/meld.jsonl \
      --labels neutral,surprise,fear,sadness,joy,disgust,anger \
      --base_feats feats/meld_rft_aft.pkl --out feats/meld_dft_aft.pkl \
      --model microsoft/deberta-v3-large --freeze_layers 8
    ;;
  train_newfeats)
    BEST="${BEST:-$UP --kl_mode fused_teacher --logit_adjust 0.5}"   # set to the best stage-1 config
    run iemocap feats/iemocap_rft_aft.pkl aft      $BEST
    run iemocap feats/iemocap_dft_aft.pkl dft_aft  $BEST
    run meld    feats/meld_rft_aft.pkl    aft      $BEST
    run meld    feats/meld_dft_aft.pkl    dft_aft  $BEST
    ;;
  *) echo "usage: $0 train|feats|train_newfeats"; exit 1 ;;
esac
python scripts/summarize_runs.py "$OUT"
