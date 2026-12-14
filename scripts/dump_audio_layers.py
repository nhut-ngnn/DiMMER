"""Dump the time-mean of EVERY hidden layer of a speech SSL model, one row per utterance.

Used to choose which layers to average for the audio features (see scripts/probe_layers.py):

  python scripts/dump_audio_layers.py --manifest data/iemocap/iemocap.jsonl --model microsoft/wavlm-large \
      --out feats/iemocap_wavlm_large_layers.npz
Output npz: utt_ids (N,), feats (N, n_layers + 1, D) float16 (index 0 = CNN/embedding output).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.extract_features import load_audio  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="microsoft/wavlm-large")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_seconds", type=float, default=20.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_cudnn", action="store_true", help="needed on old GPUs (e.g. K80)")
    args = ap.parse_args()

    from transformers import AutoFeatureExtractor, AutoModel

    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    dev = torch.device(args.device)
    fe = AutoFeatureExtractor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(dev).eval()
    recs = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    sr, max_len = fe.sampling_rate, int(args.max_seconds * fe.sampling_rate)
    feats = []
    for r in tqdm(recs, desc="audio", unit="utt", dynamic_ncols=True):
        w = load_audio(r["audio"], sr)[:max_len]
        if w.size < sr // 10:
            w = np.pad(w, (0, sr // 10 - w.size))
        x = fe(w, sampling_rate=sr, return_tensors="pt").input_values.to(dev)
        hs = model(x, output_hidden_states=True).hidden_states
        feats.append(torch.stack([h[0].mean(0) for h in hs]).half().cpu().numpy())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, utt_ids=np.array([r["utt_id"] for r in recs]), feats=np.stack(feats))
    print("saved", args.out, np.stack(feats).shape)


if __name__ == "__main__":
    main()
