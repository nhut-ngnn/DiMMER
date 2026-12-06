"""Describe the audio and visual cues of every utterance in words, for the LLM teacher.

  python scripts/make_cues.py --manifest data/iemocap/iemocap.jsonl --feats feats/iemocap_rft_aft.pkl \
      --out data/iemocap/cues.jsonl

audio : pitch (YIN F0), loudness (RMS dB), pitch variation and speaking rate (words / s), each as a z-score
        against the same speaker's other utterances (unsupervised: inputs only, no label), then binned in words.
visual: zero-shot CLIP expression probabilities on the stored face-crop CLIP image embeddings (no IEMOCAP
        training), as a z-score against the same speaker's other utterances (raw CLIP mostly says neutral).
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

EXPR = ["happy", "sad", "angry", "neutral", "surprised", "fearful", "disgusted", "frustrated"]


def audio_stats(item):
    uid, path, text = item
    import librosa
    try:
        y, sr = librosa.load(path, sr=16000)
    except Exception:
        return uid, None
    dur = max(len(y) / sr, 1e-3)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    loud = float(20 * np.log10(np.mean(rms) + 1e-6))
    f0 = librosa.yin(y, fmin=60, fmax=500, sr=sr, frame_length=1024, hop_length=256)
    voiced = f0[(rms[: len(f0)] > 0.5 * np.median(rms)) & (f0 < 490)]
    pitch = float(np.median(voiced)) if len(voiced) > 3 else np.nan
    pvar = float(np.std(np.log(voiced))) if len(voiced) > 3 else np.nan
    rate = len(text.split()) / dur
    return uid, {"pitch": pitch, "loud": loud, "pvar": pvar, "rate": rate, "dur": dur}


def word(z, lo, hi, mid=None):
    if z is None or np.isnan(z):
        return None
    if z <= -1.0:
        return lo
    if z >= 1.0:
        return hi
    return mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--feats", required=True, help="feature pickle with CLIP image embeddings ('visual')")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.manifest)]

    with Pool(args.workers) as p:
        stats = dict(p.map(audio_stats, [(r["utt_id"], r["audio"], r["text"]) for r in rows], chunksize=16))
    # speaker = session + gender (IEMOCAP: one actor per session/gender)
    spk = {r["utt_id"]: r["dialogue_id"][:5] + r["speaker"] for r in rows}
    by = defaultdict(list)
    for u, s in stats.items():
        if s:
            by[spk[u]].append(s)
    norm = {k: {f: (np.nanmean([s[f] for s in v]), np.nanstd([s[f] for s in v]) + 1e-6)
                for f in ("pitch", "loud", "pvar", "rate")} for k, v in by.items()}

    # zero-shot CLIP expression from the stored image embeddings
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    data = pickle.load(open(args.feats, "rb"))
    model, tok = CLIPModel.from_pretrained(args.clip).eval(), CLIPTokenizer.from_pretrained(args.clip)
    with torch.no_grad():
        t = model.get_text_features(**tok([f"a photo of a {e} face" for e in EXPR], padding=True, return_tensors="pt"))
        t = torch.nn.functional.normalize(t, dim=-1)
    vis = {}
    for x in data["dialogues"].values():
        v = torch.nn.functional.normalize(torch.as_tensor(np.asarray(x["visual"]), dtype=torch.float32), dim=-1)
        p = (100 * v @ t.T).softmax(-1).numpy()
        for u, pi in zip(x["utt_ids"], p):
            vis[u] = pi

    vby = defaultdict(list)
    for u, pi in vis.items():
        vby[spk[u]].append(pi)
    vnorm = {k: (np.mean(v, 0), np.std(v, 0) + 1e-6) for k, v in vby.items()}

    with open(args.out, "w") as f:
        for r in rows:
            u = r["utt_id"]
            s, cue = stats.get(u), []
            if s:
                z = {k: (s[k] - norm[spk[u]][k][0]) / norm[spk[u]][k][1] for k in norm[spk[u]]}
                for w in (word(z["loud"], "quiet", "loud"), word(z["pitch"], "low-pitched", "high-pitched"),
                          word(z["pvar"], "monotone", "expressive intonation"), word(z["rate"], "slow", "fast")):
                    if w:
                        cue.append(w)
                audio_cue = ", ".join(cue) if cue else "ordinary voice"
            else:
                z, audio_cue = {}, "no audio"
            if u in vis:   # expression that stands out against this speaker's usual face (z of the CLIP prob.)
                vz = (vis[u] - vnorm[spk[u]][0]) / vnorm[spk[u]][1]
                o = int(np.argmax(vz))
                vc = f"looks more {EXPR[o]} than usual" if vz[o] >= 1.0 else "no clear expression"
            else:
                vc = "not visible"
            f.write(json.dumps({"utt_id": u, "audio_cue": audio_cue, "visual_cue": vc,
                                "z": {k: round(float(v), 2) for k, v in z.items()},
                                "clip": [round(float(x), 3) for x in vis.get(u, [])]}) + "\n")
    print(f"wrote {args.out}: {len(rows)} utterances, audio ok {sum(1 for s in stats.values() if s)}")


if __name__ == "__main__":
    main()
