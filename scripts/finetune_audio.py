"""Fine-tune a speech SSL model (WavLM / wav2vec2 / HuBERT) on the TRAIN utterances, then use it as the
audio feature extractor (counterpart of finetune_text.py).

Utterance-level classifier: softmax-weighted sum of all hidden layers -> time mean -> Linear. The feature
encoder (CNN) and the first --freeze_layers transformer layers are frozen. The model is selected on the
"valid" dialogues (same split as train.py), so valid / test labels are never trained on. The exported
feature of an utterance is the time mean of the weighted layer sum (d = hidden size).

  python scripts/finetune_audio.py --manifest data/iemocap/iemocap.jsonl --labels hap,sad,neu,ang,exc,fru \
      --base_feats feats/iemocap_rft.pkl --out feats/iemocap_rft_aft.pkl --model microsoft/wavlm-large
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bissm_cl.data import loso_ids, split_ids  # noqa: E402
from scripts.extract_features import load_audio  # noqa: E402


class SERModel(nn.Module):
    def __init__(self, name: str, n_classes: int, freeze_layers: int):
        super().__init__()
        from transformers import AutoModel

        self.ssl = AutoModel.from_pretrained(name)
        self.frozen = [self.ssl.feature_extractor, self.ssl.feature_projection,
                       *self.ssl.encoder.layers[:freeze_layers]]
        for m in self.frozen:
            m.requires_grad_(False)
        self.ssl.feature_extractor._freeze_parameters()   # else the CNN input still tracks gradients
        n = self.ssl.config.num_hidden_layers + 1
        self.layer_w = nn.Parameter(torch.zeros(n))
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.ssl.config.hidden_size, n_classes))

    def forward(self, x, att):
        hs = self.ssl(x, attention_mask=att, output_hidden_states=True).hidden_states
        h = (torch.stack(hs, 0) * self.layer_w.softmax(0).view(-1, 1, 1, 1)).sum(0)   # (B, T, D)
        m = self.ssl._get_feature_vector_attention_mask(h.shape[1], att).unsqueeze(-1).to(h.dtype)
        emb = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(emb), emb


def batches(keys, waves, labels, bs, shuffle, crop=None):
    keys = list(keys)
    if shuffle:
        random.shuffle(keys)
    for i in range(0, len(keys), bs):
        ks = keys[i: i + bs]
        ws = []
        for k in ks:
            w = waves[k]
            if crop and w.size > crop:
                s = random.randint(0, w.size - crop) if shuffle else (w.size - crop) // 2
                w = w[s: s + crop]
            ws.append((w - w.mean()) / (w.std() + 1e-7))   # zero-mean unit-var, as the HF feature extractor
        L = max(w.size for w in ws)
        x = torch.zeros(len(ws), L)
        att = torch.zeros(len(ws), L, dtype=torch.long)
        for j, w in enumerate(ws):
            x[j, : w.size] = torch.from_numpy(w)
            att[j, : w.size] = 1
        yield ks, x, att, torch.tensor([labels[k] for k in ks])


@torch.no_grad()
def run(model, keys, waves, labels, bs, dev, desc, crop):
    model.eval()
    preds, embs = [], []
    for _, x, att, _ in tqdm(list(batches(keys, waves, labels, bs, False, crop)), desc=desc, leave=False):
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            logits, emb = model(x.to(dev), att.to(dev))
        preds.append(logits.argmax(-1).cpu()); embs.append(emb.float().cpu())
    return torch.cat(preds).numpy(), torch.cat(embs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--labels", required=True, help="comma-separated label names (same order as extract_features)")
    ap.add_argument("--base_feats", required=True, help="pickle from extract_features.py (text/visual are kept)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="microsoft/wavlm-large")
    ap.add_argument("--freeze_layers", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--train_crop", type=float, default=8.0, help="random crop (s) of training utterances")
    ap.add_argument("--max_seconds", type=float, default=20.0, help="crop (s) at eval / export")
    ap.add_argument("--valid_ratio", type=float, default=0.1)
    ap.add_argument("--loso_session", type=int, default=0,
                    help="IEMOCAP: test on this session, train/valid on the others (0 = manifest split)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import get_linear_schedule_with_warmup

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_names = args.labels.split(",")
    lab2id = {n: i for i, n in enumerate(label_names)}

    dialogs = {}
    for line in open(args.manifest, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            dialogs.setdefault(r["dialogue_id"], []).append(r)
    sp = {}
    for did, utts in dialogs.items():
        sp.setdefault(utts[0]["split"], []).append(did)
    if args.loso_session > 0:
        train_d, valid_d, test_d = loso_ids(dialogs, args.loso_session, args.valid_ratio, args.seed)
    else:
        train_d, valid_d, test_d = split_ids({"splits": sp}, args.valid_ratio, args.seed)
    print(f"dialogues train/valid/test = {len(train_d)}/{len(valid_d)}/{len(test_d)}")

    utt = lambda ds: [u["utt_id"] for d in ds for u in dialogs[d]]  # noqa: E731
    labels = {u["utt_id"]: lab2id.get(u.get("label"), -1) for us in dialogs.values() for u in us}
    tr_keys = [k for k in utt(train_d) if labels[k] >= 0]
    va_keys = [k for k in utt(valid_d) if labels[k] >= 0]
    te_keys = [k for k in utt(test_d) if labels[k] >= 0]
    waves = {u["utt_id"]: load_audio(u["audio"])[: int(args.max_seconds * 16000)]
             for us in tqdm(dialogs.values(), desc="load audio", leave=False) for u in us}
    waves = {k: (w if w.size >= 1600 else np.pad(w, (0, 1600 - w.size))) for k, w in waves.items()}

    model = SERModel(args.model, len(label_names), args.freeze_layers).to(dev)
    if dev.type == "cuda":
        for m in model.frozen:   # they run in fp16 under autocast anyway: halve their memory
            m.half()
    enc = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("ssl.")]
    head = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("ssl.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": args.lr}, {"params": head, "lr": args.head_lr}],
                            weight_decay=0.01)
    n_steps = args.epochs * ((len(tr_keys) + args.batch_size - 1) // args.batch_size) // args.grad_accum
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * n_steps), n_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    crop = int(args.train_crop * 16000)

    best, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(list(batches(tr_keys, waves, labels, args.batch_size, True, crop)),
                    desc=f"finetune ep {ep}", leave=False)
        for step, (_, x, att, y) in enumerate(pbar, 1):
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                logits, _ = model(x.to(dev), att.to(dev))
                loss = nn.functional.cross_entropy(logits.float(), y.to(dev))
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(pbar):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        p, _ = run(model, va_keys, waves, labels, args.batch_size, dev, "valid", None)
        y = [labels[k] for k in va_keys]
        wf1 = 100 * f1_score(y, p, average="weighted")
        tqdm.write(f"ep {ep} | valid WA {100 * accuracy_score(y, p):.2f} UA {100 * balanced_accuracy_score(y, p):.2f} "
                   f"WF1 {wf1:.2f}")
        if wf1 > best:
            best, best_state = wf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p, _ = run(model, te_keys, waves, labels, args.batch_size, dev, "test", None)
    y = [labels[k] for k in te_keys]
    print(f"audio-only (best valid wf1 {best:.2f}): test WA {100 * accuracy_score(y, p):.2f} "
          f"UA {100 * balanced_accuracy_score(y, p):.2f} "
          f"WF1 {100 * f1_score(y, p, average='weighted'):.2f}")

    # replace the audio features of the base pickle
    with open(args.base_feats, "rb") as f:
        data = pickle.load(f)
    all_keys = [u["utt_id"] for us in dialogs.values() for u in us]
    _, emb = run(model, all_keys, waves, labels, args.batch_size, dev, "export", None)
    emb = dict(zip(all_keys, emb))
    out = copy.copy(data)
    out["dialogues"] = {did: {**d, "audio": np.stack([emb[k] for k in d["utt_ids"]]).astype(np.float32)}
                        for did, d in data["dialogues"].items()}
    out["dims"] = {**data["dims"], "audio": int(emb[all_keys[0]].shape[0])}
    out["encoders"] = {**data.get("encoders", {}), "audio_finetune": vars(args)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print("saved", args.out, "| dims", out["dims"])


if __name__ == "__main__":
    main()
