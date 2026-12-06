#!/usr/bin/env bash
# LLM teacher on IEMOCAP 4-class: 4 cross-fitting folds over sessions 1-4, then merge into a teacher pickle.
#   bash scripts/run_teacher4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
D=feats/iemocap4_rft_aft.pkl
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
OUTD=${OUTD:-feats/teacher4}
mkdir -p $OUTD
for k in 1 2 3 4; do
  tr=$(echo 1 2 3 4 | tr ' ' '\n' | grep -v "^$k$" | paste -sd,)
  [ -f $OUTD/fold$k.npz ] || python scripts/llm_teacher.py train --data $D --manifest data/iemocap/iemocap.jsonl \
    --cues data/iemocap/cues.jsonl --model $MODEL --train_sessions $tr --predict_sessions $k,5 --out $OUTD/fold$k.npz
done
python scripts/llm_teacher.py merge --data $D --folds $OUTD/fold*.npz --out feats/iemocap4_rft_aft_teacher.pkl
echo TEACHER_DONE
