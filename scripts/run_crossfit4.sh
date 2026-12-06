#!/usr/bin/env bash
# DiMMER-LLM with cross-fitting on IEMOCAP 4-class (test = session 5, never used before the final report).
#   bash scripts/run_crossfit4.sh ; python scripts/summarize_runs.py runs/llm
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS="${SEEDS:-0 1 2 3 4}"
D=feats/iemocap4_rft_aft.pkl
S14=feats/iemocap4_rft_aft_s1-4.pkl
CF=runs/crossfit
mkdir -p $CF/logs
[ -f $S14 ] || python scripts/crossfit_dimmer.py prep --data $D --out $S14
# 1) fold DiMMER models: same settings as the full model (runs/upgrade iemocap:iemo4_rft_aft), session k held out
for s in $SEEDS; do
  for k in 1 2 3 4; do
    ls $CF/iemocap_cf_k${k}_seed${s}_*/summary.json >/dev/null 2>&1 && continue
    OMP_NUM_THREADS=2 python scripts/train.py --data $S14 --dataset iemocap --loso_session $k --seed $s \
      --tag cf_k$k --out_dir $CF --no_last_ckpt > $CF/logs/cf_k${k}_seed$s.log 2>&1 &
  done
  wait
done
echo FOLDS_DONE
# 2) collect cross-fitted predictions
for s in $SEEDS; do
  [ -f feats/iemocap4_cf_seed$s.pkl ] || python scripts/crossfit_dimmer.py collect --data $D --runs $CF --seed $s \
    --full runs/upgrade --full_tag iemo4_rft_aft --fold_tag cf --out feats/iemocap4_cf_seed$s.pkl
done
# 3) LLM stage (1.5B and 7B side by side)
for s in $SEEDS; do
  C="python scripts/train_llm_stack.py --data feats/iemocap4_cf_seed$s.pkl --manifest data/iemocap/iemocap.jsonl --seed $s --out_dir runs/llm"
  ls runs/llm/iemocap_stack15_seed${s}_*/summary.json >/dev/null 2>&1 || \
    $C --llm Qwen/Qwen2.5-1.5B-Instruct --tag stack15 > runs/llm/stack15_seed$s.log 2>&1 &
  ls runs/llm/iemocap_stack7_seed${s}_*/summary.json >/dev/null 2>&1 || \
    $C --llm Qwen/Qwen2.5-7B-Instruct --load_4bit --tag stack7 > runs/llm/stack7_seed$s.log 2>&1 &
  wait
  echo "STACK_DONE seed $s"
done
python scripts/summarize_runs.py runs/llm
echo CROSSFIT_DONE
