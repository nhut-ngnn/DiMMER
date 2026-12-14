"""Build the JSONL manifest for MELD (input of extract_features.py / finetune_text.py) from MELD.Raw.

What it reads (--root = MELD.Raw):
  {train,dev,test}_sent_emo.csv                 utterance text, speaker, emotion, Dialogue_ID, Utterance_ID
  train_splits/ dev_splits_complete/ output_repeated_splits_test/   dia<D>_utt<U>.mp4 (one clip per utterance)
  --audio_root (optional): {train,dev,test}_audio/dia<D>_utt<U>.wav  pre-extracted audio

What it writes (under --out_dir):
  meld.jsonl          one utterance per line; split train / valid (= dev) / test (the official MELD split)
  wav/<utt_id>.wav    16 kHz mono audio extracted with ffmpeg from the mp4, for utterances without a wav in
                      --audio_root (MELD has no wav for a third of dev)

Ids: dialogue "<split>_dia<D>" (Dialogue_ID restarts in every split), utterance "<dialogue>_utt<U>".
Text: MELD stores some punctuation as cp1252 control characters (\\x92 = ’, \\x97 = —, ...); they are decoded.
Utterances with neither audio nor video keep "audio": "" (zero audio feature) so the dialogue stays complete.

  python scripts/build_meld_manifest.py --root /data/MELD.Raw --audio_root /data/MELD_audio --out_dir data/meld
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from collections import Counter

from tqdm import tqdm

SPLITS = {"train": ("train", "train_splits"), "dev": ("valid", "dev_splits_complete"),
          "test": ("test", "output_repeated_splits_test")}
CP1252 = {i: bytes([i]).decode("cp1252", errors="ignore") for i in range(0x80, 0xA0)}


def fix_text(s: str) -> str:
    return " ".join(s.translate(CP1252).split())


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="MELD.Raw (csv files + mp4 folders)")
    ap.add_argument("--audio_root", default=None, help="folder with {train,dev,test}_audio/*.wav (optional)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ffmpeg", default=None, help="ffmpeg binary (default: imageio-ffmpeg's, else 'ffmpeg')")
    args = ap.parse_args()

    ff = args.ffmpeg or ffmpeg_exe()
    wav_dir = os.path.join(args.out_dir, "wav")
    os.makedirs(wav_dir, exist_ok=True)
    records, stats = [], Counter()
    for csv_split, (split, vid_dir) in SPLITS.items():
        with open(os.path.join(args.root, f"{csv_split}_sent_emo.csv"), encoding="utf-8") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: (int(r["Dialogue_ID"]), int(r["Utterance_ID"])))
        index = Counter()
        for r in tqdm(rows, desc=split, unit="utt", dynamic_ncols=True):
            d, u = int(r["Dialogue_ID"]), int(r["Utterance_ID"])
            did = f"{split}_dia{d}"
            uid = f"{did}_utt{u}"
            video = os.path.join(args.root, vid_dir, f"dia{d}_utt{u}.mp4")
            video = video if os.path.exists(video) else ""
            audio = os.path.join(args.audio_root, f"{csv_split}_audio", f"dia{d}_utt{u}.wav") if args.audio_root else ""
            if not (audio and os.path.exists(audio)):
                audio = os.path.join(wav_dir, f"{uid}.wav")
                if not os.path.exists(audio):
                    ok = bool(video) and subprocess.call(
                        [ff, "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000", audio]) == 0
                    stats["wav_extracted" if ok else "no_audio"] += 1
                    audio = audio if ok else ""
            stats["no_video"] += not video
            records.append({"dialogue_id": did, "index": index[did], "utt_id": uid, "split": split,
                            "speaker": r["Speaker"], "label": r["Emotion"], "text": fix_text(r["Utterance"]),
                            "audio": audio, "video": video})
            index[did] += 1
            stats[f"label_{r['Emotion']}"] += 1

    out = os.path.join(args.out_dir, "meld.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_dlg = Counter(s for s, _ in {(r["split"], r["dialogue_id"]) for r in records})
    n_utt = Counter(r["split"] for r in records)
    print(f"wrote {len(records)} utterances -> {out}")
    print(" | ".join(f"{s}: {n_dlg[s]} dialogues / {n_utt[s]} utt." for s in ("train", "valid", "test")))
    print("labels:", {k[6:]: v for k, v in sorted(stats.items()) if k.startswith("label_")})
    print({k: v for k, v in stats.items() if not k.startswith("label_")})


if __name__ == "__main__":
    main()
