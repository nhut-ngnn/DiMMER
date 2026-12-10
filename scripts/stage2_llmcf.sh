#!/usr/bin/env bash
# after the 4 cross-fitted Qwen folds: LLM text view (cross-fitted) in DiMMER + distillation from Qwen
cd /workspace/DiMMER
CF="runs/llm_erc/meld_q7_cf0/feats.npz runs/llm_erc/meld_q7_cf1/feats.npz runs/llm_erc/meld_q7_cf2/feats.npz runs/llm_erc/meld_q7_cf3/feats.npz"
python scripts/add_llm_view.py --base feats/meld_mtext_wavlm_aux.pkl --feats $CF runs/llm_erc/meld_q7_s0/feats.npz --out feats/meld_mtext_llmcf_aux.pkl
python scripts/add_llm_view.py --base feats/meld_mtext_wavlm_aux.pkl --feats $CF runs/llm_erc/meld_q7_s0/feats.npz --out feats/meld_llmcf_aux.pkl --replace
python scripts/llm_oof.py --data feats/meld_mtext_wavlm_aux.pkl --runs runs/llm_erc/meld_q7_cf0 runs/llm_erc/meld_q7_cf1 runs/llm_erc/meld_q7_cf2 runs/llm_erc/meld_q7_cf3
B="--dataset meld --graph post --crf 1 --aux_aff 0.5 --aux_shift 0.5 --crop 0.5 --crop_min 0.5 --no_last_ckpt --out_dir runs/upgrade"
mkdir -p runs/upgrade/logs
set -f   # keep the --distill glob for train.py
n=0
for cfg in "llmcfview|feats/meld_mtext_llmcf_aux.pkl|" \
           "llmcfonly|feats/meld_llmcf_aux.pkl|" \
           "llmcfview_kd1|feats/meld_mtext_llmcf_aux.pkl|--distill runs/llm_erc/meld_q7_cf*" \
           "kdqwen1|feats/meld_mtext_wavlm_aux.pkl|--distill runs/llm_erc/meld_q7_cf*" \
           "ref|feats/meld_mtext_wavlm_aux.pkl|"; do
  IFS="|" read -r name data extra <<< "$cfg"
  tag=mt_graph_post_crf1_aff05sh05_c05_$name
  for s in 0 1 2 3 4; do
    OMP_NUM_THREADS=1 python scripts/train.py $B --data $data $extra --seed $s --tag $tag > runs/upgrade/logs/meld_${tag}_seed$s.log 2>&1 &
    n=$((n+1)); if [ $n -ge 10 ]; then wait -n; n=$((n-1)); fi
  done
done
wait
python scripts/summarize_runs.py runs/upgrade
python scripts/ensemble_seeds.py runs/upgrade
echo STAGE2_DONE
