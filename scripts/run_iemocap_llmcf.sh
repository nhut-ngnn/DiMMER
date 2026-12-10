#!/usr/bin/env bash
# IEMOCAP: Qwen2.5-7B cross-fitted by session (folds 1-4) + full model (test), then DiMMER on the Qwen text features
# usage: bash go_iemo.sh <base pkl> <name> <parallel qwen jobs>
BASE=$1; NAME=$2; PQ=${3:-1}
pip install -q "torch==2.4.1" transformers==4.44.2 peft==0.12.0 accelerate scikit-learn scipy tqdm sentencepiece protobuf huggingface_hub > /workspace/setup.log 2>&1
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
huggingface-cli download Qwen/Qwen2.5-7B-Instruct >> /workspace/setup.log 2>&1
cd /workspace/DiMMER
Q="python scripts/llm_erc.py --data $BASE --manifest data/iemocap/iemocap.jsonl --llm Qwen/Qwen2.5-7B-Instruct --loso_session 5 --evals_per_epoch 3"
n=0
for k in full 1 2 3 4; do
  if [ $k = full ]; then $Q --out runs/llm_erc/${NAME}_q7_full > /workspace/q_${k}.log 2>&1 &
  else $Q --fold $k --out runs/llm_erc/${NAME}_q7_cf$k > /workspace/q_${k}.log 2>&1 & fi
  n=$((n+1)); if [ $n -ge $PQ ]; then wait -n; n=$((n-1)); fi
done
wait
python scripts/add_llm_view.py --base $BASE --replace --out feats/${NAME}_llmcf_aux.pkl \
  --feats runs/llm_erc/${NAME}_q7_cf1/feats.npz runs/llm_erc/${NAME}_q7_cf2/feats.npz runs/llm_erc/${NAME}_q7_cf3/feats.npz runs/llm_erc/${NAME}_q7_cf4/feats.npz runs/llm_erc/${NAME}_q7_full/feats.npz
B="--dataset iemocap --graph pre --graph_speaker --crf 1 --aux_aff 1.0 --crop 0.5 --crop_min 0.5 --no_last_ckpt --out_dir runs/upgrade"
mkdir -p runs/upgrade/logs
for cfg in "llmcfonly|feats/${NAME}_llmcf_aux.pkl" "ref|$BASE"; do
  IFS="|" read -r tagx data <<< "$cfg"; tag=${NAME}_graph_prespk_crf1_aff10_c05_$tagx
  for s in 0 1 2 3 4; do OMP_NUM_THREADS=1 python scripts/train.py $B --data $data --seed $s --tag $tag > runs/upgrade/logs/${tag}_seed$s.log 2>&1 & done
done
wait
grep -h FINAL /workspace/q_*.log
python scripts/summarize_runs.py runs/upgrade
python scripts/ensemble_seeds.py runs/upgrade
echo IEMO_DONE
