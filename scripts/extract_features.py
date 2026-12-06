"""Extract frozen utterance-level features with BERT / Wav2Vec2.0 / CLIP.

Input: a JSONL manifest, one utterance per line:
  {"dialogue_id": "Ses01F_impro01", "index": 0, "utt_id": "Ses01F_impro01_F000",
   "split": "train", "speaker": "F", "label": "neu", "text": "Excuse me.",
   "audio": "/data/iemocap/wav/Ses01F_impro01_F000.wav",
   "video": "/data/iemocap/clips/Ses01F_impro01_F000.mp4"      # or
   "frames_dir": "/data/iemocap/faces/Ses01F_impro01_F000/"}    # pre-cropped faces (recommended)

Output: a pickle in the format documented in dimmer/data.py.

Example:
  python scripts/extract_features.py --manifest iemocap.jsonl --out feats/iemocap_bert_w2v_clip.pkl \
      --labels hap,sad,neu,ang,exc,fru --device cuda
  # re-extract only the audio, copy text / visual from an existing pickle
  python scripts/extract_features.py --manifest iemocap.jsonl --out feats/iemocap_wavlm.pkl \
      --labels hap,sad,neu,ang,exc,fru --modalities a --base_feats feats/iemocap_bert_w2v_clip.pkl \
      --audio_model microsoft/wavlm-large --audio_layers 6,7,8,9,10,11,12
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dimmer.encoders import BertTextEncoder, ClipVisualEncoder, Wav2Vec2AudioEncoder  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    """wav/flac via soundfile; anything else (mp4, ...) via librosa/audioread (needs ffmpeg).
    An empty path (utterance without audio) gives 100 ms of silence."""
    if not path:
        return np.zeros(sr // 10, dtype=np.float32)
    try:
        import soundfile as sf

        w, s = sf.read(path, dtype="float32", always_2d=True)
        w = w.mean(1)
    except Exception:
        import librosa

        return librosa.load(path, sr=sr, mono=True)[0].astype(np.float32)
    if s != sr:
        from scipy.signal import resample_poly

        g = np.gcd(s, sr)
        w = resample_poly(w, sr // g, s // g).astype(np.float32)
    return w


def load_frames(rec: dict, k: int):
    from PIL import Image

    if rec.get("frames_dir"):
        files = sorted(f for f in glob.glob(os.path.join(rec["frames_dir"], "*"))
                       if f.lower().endswith(IMG_EXT))
        if not files:
            return []
        idx = np.linspace(0, len(files) - 1, num=min(k, len(files))).round().astype(int)
        return [Image.open(files[i]).convert("RGB") for i in idx]
    if rec.get("video"):
        import cv2

        cv2.setNumThreads(1)   # OpenCV otherwise starts one thread per host core in every loader worker
        cap = cv2.VideoCapture(rec["video"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        if n > 0:
            for i in np.linspace(0, n - 1, num=min(k, n)).round().astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, fr = cap.read()
                if ok:
                    frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        cap.release()
        return frames
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", required=True, help="comma-separated label names, defines class ids")
    ap.add_argument("--text_model", default="bert-base-uncased")
    ap.add_argument("--text_pooling", default="cls", choices=["cls", "mean"])
    ap.add_argument("--text_layers", default="-1", help="e.g. -1 or -1,-2,-3,-4 (averaged)")
    ap.add_argument("--text_context", type=int, default=0,
                    help="prepend the previous N utterances (separated by [SEP]) to each utterance")
    ap.add_argument("--audio_model", default="facebook/wav2vec2-base")
    ap.add_argument("--audio_layers", default="-1")
    ap.add_argument("--visual_model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--visual_embed", default="proj", choices=["proj", "pooled"],
                    help="proj: CLIP image embedding (512 for ViT-B/32); pooled: output before the "
                         "projection (1024 for ViT-L/14)")
    ap.add_argument("--n_frames", type=int, default=8)
    ap.add_argument("--speaker_mode", default="global", choices=["global", "local"],
                    help="global: one id per speaker name in the dataset (Eq. 3); "
                         "local: index of first appearance within the dialogue (MMGCN-style for MELD)")
    ap.add_argument("--modalities", default="t,a,v", help="modalities to extract, e.g. 'a' or 't,a'")
    ap.add_argument("--base_feats", default=None,
                    help="pickle to copy the other modalities from (required unless --modalities t,a,v)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0,
                    help="> 0: load the audio / video of the dialogues in parallel worker processes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_cudnn", action="store_true", help="needed on old GPUs (e.g. K80)")
    args = ap.parse_args()
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False

    label_names = args.labels.split(",")
    lab2id = {n: i for i, n in enumerate(label_names)}
    ints = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731

    recs = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    dialogs = defaultdict(list)
    for r in recs:
        dialogs[r["dialogue_id"]].append(r)
    for d in dialogs.values():
        d.sort(key=lambda r: r["index"])

    mods = set(args.modalities.split(","))
    assert mods <= {"t", "a", "v"}, args.modalities
    base = None
    if mods != {"t", "a", "v"}:
        if not args.base_feats:
            raise SystemExit("--base_feats is required to copy the modalities not in --modalities")
        with open(args.base_feats, "rb") as f:
            base = pickle.load(f)

    dev = torch.device(args.device)
    te = BertTextEncoder(args.text_model, args.text_pooling, ints(args.text_layers)).to(dev) if "t" in mods else None
    ae = Wav2Vec2AudioEncoder(args.audio_model, ints(args.audio_layers)).to(dev) if "a" in mods else None
    ve = ClipVisualEncoder(args.visual_model, embed=args.visual_embed).to(dev) if "v" in mods else None
    sep = f" {te.tok.sep_token} " if te and te.tok.sep_token else " "

    spk_vocab: dict = {}
    dims = dict(base["dims"]) if base else {}
    dims.update({k: e.dim for k, e in (("text", te), ("audio", ae), ("visual", ve)) if e is not None})
    out = {"dialogues": {}, "splits": defaultdict(list), "label_names": label_names, "dims": dims,
           "encoders": {**(base.get("encoders", {}) if base else {}), **vars(args)}}

    def _shrink(im, short=224):
        """CLIP's first step (bicubic resize of the shortest side to 224), done in the worker: MELD frames are
        1280x720 and resizing them in the main process made extraction CPU-bound."""
        from PIL import Image

        w, h = im.size
        if min(w, h) <= short:
            return im
        r = short / min(w, h)
        return im.resize((max(short, round(w * r)), max(short, round(h * r))), Image.BICUBIC)

    class _Raw(torch.utils.data.Dataset):   # audio / frames of one dialogue, loaded in a worker
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            did, utts = self.items[i]
            waves = [load_audio(u["audio"]) for u in utts] if "a" in mods else None
            frames = [[_shrink(im) for im in load_frames(u, args.n_frames)] for u in utts] if "v" in mods else None
            return did, utts, waves, frames

    loader = torch.utils.data.DataLoader(_Raw(list(dialogs.items())), batch_size=None, shuffle=False,
                                         num_workers=args.num_workers, collate_fn=lambda x: x)
    for did, utts, waves, frames in tqdm(loader, total=len(dialogs), desc="extract", unit="dlg", dynamic_ncols=True):
        utt_ids = [u.get("utt_id", f"{did}_{u['index']}") for u in utts]
        if base:
            b = base["dialogues"][did]
            assert list(b["utt_ids"]) == utt_ids, f"{did}: utterances differ from --base_feats"
        if te:
            texts = []
            for i, u in enumerate(utts):
                ctx = [x["text"] for x in utts[max(0, i - args.text_context): i]]
                texts.append(sep.join(ctx + [u["text"]]) if ctx else u["text"])
            T = torch.cat([te(texts[i: i + args.batch_size]).cpu()
                           for i in range(0, len(texts), args.batch_size)]).numpy()
        else:
            T = b["text"]
        A = ae(waves).cpu().numpy() if ae else b["audio"]
        V = ve(frames).cpu().numpy() if ve else b["visual"]

        if args.speaker_mode == "global":
            spk = [spk_vocab.setdefault(u["speaker"], len(spk_vocab)) for u in utts]
        else:
            local: dict = {}
            spk = [local.setdefault(u["speaker"], len(local)) for u in utts]
            for s in spk:
                spk_vocab.setdefault(s, s)

        out["dialogues"][did] = {
            "text": np.asarray(T, dtype=np.float32), "audio": np.asarray(A, dtype=np.float32),
            "visual": np.asarray(V, dtype=np.float32), "speakers": spk,
            "labels": [lab2id.get(u.get("label"), -1) for u in utts],   # unknown label -> ignored
            "utt_ids": utt_ids,
        }
        out["splits"][utts[0]["split"]].append(did)

    out["splits"] = dict(out["splits"])
    out["speaker_vocab"] = spk_vocab
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print("saved", args.out, "| dims", out["dims"], "| speakers", len(spk_vocab),
          "| splits", {k: len(v) for k, v in out["splits"].items()})


if __name__ == "__main__":
    main()
