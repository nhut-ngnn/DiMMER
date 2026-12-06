#!/usr/bin/env bash
# Whole pipeline from the raw corpora (README steps), one dataset at a time:
#   RAW=/workspace/raw bash scripts/pipeline_from_scratch.sh meld
#   RAW=/workspace/raw bash scripts/pipeline_from_scratch.sh iemocap
# Steps whose output already exists are skipped, so the script can be re-run after a failure.
set -euo pipefail
cd "$(dirname "$0")/.."
DS=${1:?meld|iemocap}
RAW=${RAW:-/data}
mkdir -p data feats

if [ "$DS" = meld ]; then
  LABELS=neutral,surprise,fear,sadness,joy,disgust,anger
  MAN=data/meld/meld.jsonl; LOSO=""
  [ -f $MAN ] || python scripts/build_meld_manifest.py --root "$RAW/MELD.Raw" --out_dir data/meld
else
  LABELS=hap,sad,neu,ang,exc,fru
  MAN=data/iemocap/iemocap.jsonl; LOSO="--loso_session 5"
  # checked with --check_layout: the woman is on the LEFT in SesNF dialogues but on the RIGHT in SesNM ones
  # (README's "--female_side left" crops the listener instead of the speaker in every SesNM dialogue)
  FEMALE_SIDE=${FEMALE_SIDE:-Ses01F=left,Ses01M=right,Ses02F=left,Ses02M=right,Ses03F=left,Ses03M=right,Ses04F=left,Ses04M=right,Ses05F=left,Ses05M=right}
  [ -f $MAN ] || python scripts/build_iemocap_manifest.py --root "$RAW/IEMOCAP_full_release" --out_dir data/iemocap \
      --female_side "$FEMALE_SIDE" --n_frames 8 --face_detect
fi

# 1) frozen features (text / audio placeholders are replaced below; visual = CLIP ViT-B/32)
[ -f feats/$DS.pkl ] || python scripts/extract_features.py --manifest $MAN --out feats/$DS.pkl --labels $LABELS --device cuda \
    --num_workers ${NUM_WORKERS:-16}
# 2) RoBERTa-large fine-tuned with +-8 utterances of context
[ -f feats/${DS}_rft.pkl ] || python scripts/finetune_text.py --manifest $MAN --labels $LABELS \
    --base_feats feats/$DS.pkl --out feats/${DS}_rft.pkl --model roberta-large $LOSO --freeze_layers 8 \
    --save_model feats/rft_model_$DS
# 3) WavLM-large: dump every layer, choose a window of layers by probing (CV / valid, never test)
[ -f feats/${DS}_wavlm_large_layers.npz ] || python scripts/dump_audio_layers.py --manifest $MAN \
    --model microsoft/wavlm-large --out feats/${DS}_wavlm_large_layers.npz
[ -f feats/${DS}_rft_wavlm.pkl ] || python scripts/probe_layers.py --layers feats/${DS}_wavlm_large_layers.npz \
    --data feats/$DS.pkl --base_feats feats/${DS}_rft.pkl --out feats/${DS}_rft_wavlm.pkl
echo "PIPELINE_DONE $DS -> feats/${DS}_rft_wavlm.pkl"
