"""Build the JSONL manifest for IEMOCAP from the official `IEMOCAP_full_release` folder.

What it reads (per session SesN, N=1..5):
  SesN/dialog/EmoEvaluation/<dialog>.txt    utterance id, [start - end] time, majority label
  SesN/dialog/transcriptions/<dialog>.txt   utterance text
  SesN/sentences/wav/<dialog>/<utt>.wav     utterance-level audio (16 kHz)
  SesN/dialog/avi/DivX/<dialog>.avi         dialogue-level video, two actors side by side

What it writes (under --out_dir):
  iemocap.jsonl                  one utterance per line (input of extract_features.py)
  faces/<utt_id>/000.jpg ...     K frames per utterance, cropped to the SPEAKER's half of the frame
                                 (optionally to the detected face)
  layout_check/<SesNX>.jpg       (with --check_layout) one frame per session/prefix, to see which
                                 side the female actor sits on

Protocol (same as DialogueRNN / MMGCN, Table 1 of BiSSM-CL):
  * 6 classes: hap, sad, neu, ang, exc, fru. Other labels (xxx, oth, sur, fea, dis) are DROPPED
    from the dialogue -> 7,433 utterances, 151 dialogues. Use --keep_other to keep them as
    unlabeled context (label "xxx", ignored by the loss).
  * Sessions 1-4 -> "train" (120 dialogues, 5,810 utt.), Session 5 -> "test" (31 dialogues, 1,623 utt.).
    --valid_ratio (default 10%) of the train dialogues are then moved to "valid" (random, --seed), so the
    manifest has 3 splits: train / valid / test. train.py uses them only with --loso_session 0; by default it
    re-splits by session (leave-one-session-out, same valid draw), which gives the same split for session 5.

Usage:
  # step 1: look at which side the female actor is on in each session
  python scripts/build_iemocap_manifest.py --root /data/IEMOCAP_full_release --out_dir data/iemocap --check_layout
  # step 2: build manifest + speaker crops (e.g. if the woman is always on the left)
  python scripts/build_iemocap_manifest.py --root /data/IEMOCAP_full_release --out_dir data/iemocap \
      --female_side left --n_frames 8 --face_detect
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np
from tqdm import tqdm

SIX = ("hap", "sad", "neu", "ang", "exc", "fru")
EMO_RE = re.compile(r"^\[(\d+\.\d+)\s*-\s*(\d+\.\d+)\]\s+(\S+)\s+(\w+)\s+\[")
TXT_RE = re.compile(r"^(\S+)\s+\[[\d.]+-[\d.]+\]:\s*(.*)$")


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_emo(path):
    utts = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = EMO_RE.match(line.strip())
            if m:
                s, e, uid, lab = m.groups()
                utts.append({"utt_id": uid, "start": float(s), "end": float(e), "label": lab})
    return utts


def parse_transcription(path):
    texts = {}
    if not os.path.exists(path):
        return texts
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = TXT_RE.match(line.strip())
            if m:
                texts[m.group(1)] = m.group(2).strip()
    return texts


def speaker_of(utt_id: str) -> str:
    return utt_id.split("_")[-1][0]  # 'Ses01F_impro01_F000' -> 'F'


def parse_side_map(s: str | None) -> dict:
    """'left' | 'right' | 'Ses01F=left,Ses01M=right,Ses02=left,...' (keys: 'SesNX', 'SesN' or '*')."""
    if not s:
        return {}
    if s in ("left", "right"):
        return {"*": s}
    out = {}
    for kv in s.split(","):
        k, v = kv.split("=")
        assert v in ("left", "right"), kv
        out[k.strip()] = v.strip()
    return out


def female_side(dialog: str, side_map: dict) -> str | None:
    return side_map.get(dialog[:6]) or side_map.get(dialog[:5]) or side_map.get("*")


# --------------------------------------------------------------------------- #
# Video
# --------------------------------------------------------------------------- #
class FaceCropper:
    def __init__(self, enabled: bool, margin: float = 0.25):
        self.enabled = enabled
        self.margin = margin
        self.last = {}  # side -> bbox, reused when detection fails
        if enabled:
            import cv2

            if not hasattr(cv2, "CascadeClassifier"):  # removed from the main module in OpenCV 5
                tqdm.write(f"WARNING: OpenCV {cv2.__version__} has no Haar CascadeClassifier; --face_detect "
                           f"is ignored and the speaker's half-frame is used. Install 'opencv-python<5' to enable it.")
                self.enabled = False
                return
            self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def __call__(self, half, key):
        if not self.enabled:
            return half
        import cv2

        gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
        faces = self.det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces):
            self.last[key] = max(faces, key=lambda b: b[2] * b[3])
        if key not in self.last:
            return half
        x, y, w, h = self.last[key]
        H, W = half.shape[:2]
        mx, my = int(w * self.margin), int(h * self.margin)
        return half[max(0, y - my): min(H, y + h + my), max(0, x - mx): min(W, x + w + mx)]


def extract_dialog_frames(video, utts, n_frames, fem_side, out_root, cropper):
    """Read the dialogue video ONCE, sequentially, and save K speaker-side crops per utterance."""
    import cv2

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9
    want = defaultdict(list)  # frame index -> [(utt_id, k, side)]
    for u in utts:
        side = fem_side if speaker_of(u["utt_id"]) == "F" else ("right" if fem_side == "left" else "left")
        ts = np.linspace(u["start"], u["end"], n_frames + 2)[1:-1]
        for k, t in enumerate(ts):
            want[min(int(round(t * fps)), n_total - 1)].append((u["utt_id"], k, side))
        os.makedirs(os.path.join(out_root, u["utt_id"]), exist_ok=True)
    last_needed, idx, saved = max(want) if want else -1, 0, 0
    while idx <= last_needed:
        if not cap.grab():
            break
        if idx in want:
            ok, frame = cap.retrieve()
            if ok:
                W = frame.shape[1]
                halves = {"left": frame[:, : W // 2], "right": frame[:, W // 2:]}
                for uid, k, side in want[idx]:
                    crop = cropper(halves[side], (video, side))
                    cv2.imwrite(os.path.join(out_root, uid, f"{k:03d}.jpg"), crop)
                    saved += 1
        idx += 1
    cap.release()
    return saved


def dump_layout_check(root, out_dir):
    """Save one mid-dialogue frame per session prefix (Ses01F, Ses01M, ...) with a centre line."""
    import cv2

    os.makedirs(out_dir, exist_ok=True)
    done = set()
    for avi in sorted(glob.glob(os.path.join(root, "Session*", "dialog", "avi", "DivX", "*.avi"))):
        key = os.path.basename(avi)[:6]
        if key in done:
            continue
        cap = cv2.VideoCapture(avi)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        H, W = fr.shape[:2]
        cv2.line(fr, (W // 2, 0), (W // 2, H), (0, 0, 255), 2)
        cv2.putText(fr, f"{key}: is the WOMAN left or right?", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, f"{key}.jpg"), fr)
        done.add(key)
    print(f"saved {len(done)} layout images to {out_dir}. Then rerun with e.g. "
          f"--female_side left  or  --female_side Ses01F=left,Ses01M=right,...")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to IEMOCAP_full_release")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--check_layout", action="store_true")
    ap.add_argument("--female_side", default=None,
                    help="'left' | 'right' | 'Ses01F=left,Ses01M=left,...' (needed for video crops)")
    ap.add_argument("--no_video", action="store_true", help="skip frames (visual features = 0)")
    ap.add_argument("--n_frames", type=int, default=8)
    ap.add_argument("--face_detect", action="store_true", help="crop to the detected face (OpenCV Haar)")
    ap.add_argument("--keep_other", action="store_true",
                    help="keep non-6-class utterances as unlabeled context instead of dropping them")
    ap.add_argument("--test_sessions", default="5")
    ap.add_argument("--valid_ratio", type=float, default=0.1,
                    help="fraction of train dialogues moved to 'valid' (0 = train/test only)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the train/valid draw")
    args = ap.parse_args()

    if args.check_layout:
        dump_layout_check(args.root, os.path.join(args.out_dir, "layout_check"))
        return

    side_map = parse_side_map(args.female_side)
    test_sessions = {f"Session{s}" for s in args.test_sessions.split(",")}
    faces_root = os.path.join(args.out_dir, "faces")
    cropper = FaceCropper(args.face_detect)
    os.makedirs(args.out_dir, exist_ok=True)

    records, stats, missing = [], Counter(), Counter()
    sessions = sorted(d for d in os.listdir(args.root) if re.fullmatch(r"Session\d", d))
    for sess in sessions:
        split = "test" if sess in test_sessions else "train"
        emo_files = sorted(glob.glob(os.path.join(args.root, sess, "dialog", "EmoEvaluation", "Ses*.txt")))
        for emo in tqdm(emo_files, desc=f"{sess} ({split})", unit="dlg", dynamic_ncols=True):
            dialog = os.path.splitext(os.path.basename(emo))[0]
            texts = parse_transcription(os.path.join(args.root, sess, "dialog", "transcriptions", f"{dialog}.txt"))
            utts = sorted(parse_emo(emo), key=lambda u: u["start"])
            if not args.keep_other:
                utts = [u for u in utts if u["label"] in SIX]
            if not utts:
                continue

            if not args.no_video:
                fs = female_side(dialog, side_map)
                video = os.path.join(args.root, sess, "dialog", "avi", "DivX", f"{dialog}.avi")
                if fs is None:
                    raise SystemExit(f"No --female_side for {dialog[:6]}. Run --check_layout first, "
                                     f"or pass --no_video.")
                if os.path.exists(video):
                    stats["frames"] += extract_dialog_frames(video, utts, args.n_frames, fs, faces_root, cropper)
                else:
                    missing["video"] += 1

            for i, u in enumerate(utts):
                wav = os.path.join(args.root, sess, "sentences", "wav", dialog, f"{u['utt_id']}.wav")
                if not os.path.exists(wav):
                    missing["audio"] += 1
                if u["utt_id"] not in texts:
                    missing["text"] += 1
                rec = {"dialogue_id": dialog, "index": i, "utt_id": u["utt_id"], "split": split,
                       "speaker": speaker_of(u["utt_id"]),
                       "label": u["label"] if u["label"] in SIX else "xxx",
                       "text": texts.get(u["utt_id"], ""), "audio": wav,
                       "start": u["start"], "end": u["end"]}
                if not args.no_video:
                    rec["frames_dir"] = os.path.join(faces_root, u["utt_id"])
                records.append(rec)
                stats[f"label_{rec['label']}"] += 1

    # carve "valid" out of the train dialogues (same draw as bissm_cl.data.split_ids)
    train_dlg = list(dict.fromkeys(r["dialogue_id"] for r in records if r["split"] == "train"))
    random.Random(args.seed).shuffle(train_dlg)
    valid_dlg = set(train_dlg[: int(round(len(train_dlg) * args.valid_ratio))])
    for r in records:
        if r["dialogue_id"] in valid_dlg:
            r["split"] = "valid"
    n_utt = Counter(r["split"] for r in records)
    n_dlg = Counter(s for s, _ in {(r["split"], r["dialogue_id"]) for r in records})

    out = os.path.join(args.out_dir, "iemocap.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"wrote {len(records)} utterances -> {out}")
    print(" | ".join(f"{s}: {n_dlg[s]} dialogues / {n_utt[s]} utt." for s in ("train", "valid", "test")))
    print(f"train+valid: {n_dlg['train'] + n_dlg['valid']} / {n_utt['train'] + n_utt['valid']} | "
          f"test: {n_dlg['test']} / {n_utt['test']} (expected 120/5810 and 31/1623 for the 6-class protocol)")
    print("labels:", {k[6:]: v for k, v in sorted(stats.items()) if k.startswith("label_")})
    if not args.no_video:
        print("frames saved:", stats["frames"])
    if missing:
        print("WARNING missing:", dict(missing))


if __name__ == "__main__":
    main()
