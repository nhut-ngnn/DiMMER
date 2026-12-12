#!/usr/bin/env bash
# Copy the repository (HEAD) and the features of one dataset to a pod:
#   bash docker/pod_sync.sh <ip> <port> meld|iemocap|all
# Features are read from the unpacked pod backups in $B (feats/, data/, runs/ as on the pods).
set -euo pipefail
IP=$1; PORT=$2; WHAT=${3:-meld}
B=${B:-/mnt/extra/fpt/nhut/dimmer_pod_backup/unpacked}
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $HOME/.ssh/id_ed25519 -p $PORT root@$IP"
cd "$(dirname "$0")/.."
git archive --format=tar HEAD | $SSH 'mkdir -p /workspace/DiMMER && cd /workspace/DiMMER && tar xf - --no-same-owner'
case $WHAT in
  meld)    M="feats/meld_llmcf_aux.pkl feats/meld_mtext_wavlm_aux.pkl feats/meld_mtext_wavlm.pkl data/meld/meld.jsonl" ;;
  iemocap) M="feats/iemocap_cf_aft_aux.pkl feats/iemocap4_mt_cf_aux.pkl feats/iemocap_mt_cf.pkl feats/iemo6_llmcf_aux.pkl feats/iemo4_llmcf_aux.pkl data/iemocap/iemocap.jsonl" ;;
  all)     M="feats data" ;;
  *) echo "meld|iemocap|all"; exit 1 ;;
esac
(cd "$B" && tar cf - $M) | $SSH 'cd /workspace/DiMMER && tar xf - --no-same-owner && ls -la feats'
