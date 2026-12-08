"""LLM emotion classifier for conversations (InstructERC-style context prompt, LoRA, classification head).

Each target utterance is shown with its dialogue context (previous --ctx_prev and next --ctx_next utterances, with
speaker names); the last-token hidden state of the LLM feeds a linear head over the emotion classes.
Training uses the train split only; the epoch / checkpoint is chosen on valid WF1; test is scored once at the end.
Outputs <out>/probs.npz (valid/test probabilities in the same order as scripts/train.py's best_probs.npz) and
<out>/feats.npz (last-token hidden state of every utterance, for use as a text view).

  python scripts/llm_erc.py --data feats/meld_mtext_wavlm_aux.pkl --manifest data/meld/meld.jsonl \
      --llm Qwen/Qwen2.5-7B-Instruct --out runs/llm_erc/meld_q7_s0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def build_examples(data, manifest, split_ids, ctx_prev, ctx_next, label_names, max_chars=300):
    rows = defaultdict(dict)
    for line in open(manifest):
        r = json.loads(line)
        rows[r["dialogue_id"]][r["utt_id"]] = r
    names = ", ".join(label_names)
    ex = []
    for did in split_ids:
        dlg = data["dialogues"][did]
        utts = [rows[did][u] for u in dlg["utt_ids"]]
        for t, u in enumerate(utts):
            y = int(dlg["labels"][t])
            if y < 0:
                continue
            lines = []
            for j in range(max(0, t - ctx_prev), min(len(utts), t + ctx_next + 1)):
                tx = utts[j]["text"].strip()[:max_chars]
                mark = " <<TARGET>>" if j == t else ""
                lines.append(f"{utts[j]['speaker']}: {tx}{mark}")
            prompt = (f"Conversation:\n" + "\n".join(lines) +
                      f"\n\nWhich emotion does {u['speaker']} express in the utterance marked <<TARGET>> "
                      f"(\"{u['text'].strip()[:max_chars]}\")? Options: {names}.\nAnswer:")
            ex.append({"uid": dlg["utt_ids"][t], "prompt": prompt, "y": y})
    return ex


class Clf(nn.Module):
    def __init__(self, lm, n_cls):
        super().__init__()
        self.lm = lm
        h = lm.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, n_cls))

    def forward(self, ids, att):
        out = self.lm(input_ids=ids, attention_mask=att, output_hidden_states=False, use_cache=False, return_dict=True)
        hs = out.last_hidden_state                       # left padding -> last position is the last token
        last = hs[:, -1].float()
        return self.head(last), last


def batches(ex, bs, shuffle, rng):
    idx = list(range(len(ex)))
    if shuffle:
        rng.shuffle(idx)
        # bucket by length inside chunks of 50 batches to limit padding
        ch = bs * 50
        idx = sum([sorted(idx[i:i + ch], key=lambda k: len(ex[k]["prompt"])) for i in range(0, len(idx), ch)], [])
        bl = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        rng.shuffle(bl)
        return bl
    idx = sorted(idx, key=lambda k: len(ex[k]["prompt"]))
    return [idx[i:i + bs] for i in range(0, len(idx), bs)]


def encode(tok, ex, b, max_len, dev):
    enc = tok([ex[k]["prompt"] for k in b], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    return enc["input_ids"].to(dev), enc["attention_mask"].to(dev)


@torch.no_grad()
def predict(model, tok, ex, bs, max_len, dev, want_feats=False):
    model.eval()
    probs = np.zeros((len(ex), model.head[1].out_features), np.float32)
    feats = None
    for b in batches(ex, bs, False, None):
        ids, att = encode(tok, ex, b, max_len, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, h = model(ids, att)
        probs[b] = z.float().softmax(-1).cpu().numpy()
        if want_feats:
            if feats is None:
                feats = np.zeros((len(ex), h.shape[1]), np.float16)
            feats[b] = h.cpu().numpy().astype(np.float16)
    model.train()
    return probs, feats


def score(y, p):
    q = p.argmax(-1)
    return {"wa": 100 * accuracy_score(y, q), "ua": 100 * balanced_accuracy_score(y, q),
            "wf1": 100 * f1_score(y, q, average="weighted")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx_prev", type=int, default=12)
    ap.add_argument("--ctx_next", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--evals_per_epoch", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_feats", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/config.json", "w"), indent=1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda"

    data = pickle.load(open(args.data, "rb"))
    sp = data["splits"]
    labels = list(data["label_names"])
    ex = {s: build_examples(data, args.manifest, sp[s], args.ctx_prev, args.ctx_next, labels)
          for s in ("train", "valid", "test")}
    print({s: len(v) for s, v in ex.items()}, flush=True)
    print(ex["train"][5]["prompt"], flush=True)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.llm)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModel.from_pretrained(args.llm, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.enable_input_require_grads()
    lm = get_peft_model(lm, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                       "gate_proj", "up_proj", "down_proj"]))
    model = Clf(lm, len(labels)).to(dev)
    model.head.to(torch.float32)
    lora_p = [p for n, p in model.lm.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": args.lr},
                             {"params": model.head.parameters(), "lr": args.lr_head}], weight_decay=0.0)
    rng = random.Random(args.seed)
    steps_per_epoch = math.ceil(len(ex["train"]) / args.bs / args.accum)
    total = int(steps_per_epoch * args.epochs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    eval_every = max(1, steps_per_epoch // args.evals_per_epoch)

    yv = np.array([e["y"] for e in ex["valid"]])
    model.train()
    best, step, t0, log = -1.0, 0, time.time(), []
    done = False
    while not done:
        bl = batches(ex["train"], args.bs, True, rng)
        run_loss = 0.0
        for i, b in enumerate(bl):
            ids, att = encode(tok, ex["train"], b, args.max_len, dev)
            y = torch.tensor([ex["train"][k]["y"] for k in b], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model(ids, att)
            loss = F.cross_entropy(z.float(), y) / args.accum
            loss.backward()
            run_loss += loss.item()
            if (i + 1) % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(lora_p + list(model.head.parameters()), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                print(f"step {step}/{total} loss {run_loss / 20:.4f} {time.time() - t0:.0f}s", flush=True)
                run_loss = 0.0
            if step % eval_every == 0 or step == total:
                pv, _ = predict(model, tok, ex["valid"], args.bs * 4, args.max_len, dev)
                s = score(yv, pv)
                log.append({"step": step, **s})
                print(f"== step {step} valid {s}", flush=True)
                if s["wf1"] > best:
                    best = s["wf1"]
                    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
                          if "lora_" in k or k.startswith("head.")}
                    torch.save({"state": sd, "step": step, "valid": s}, f"{args.out}/best.pt")
                json.dump(log, open(f"{args.out}/log.json", "w"), indent=1)
            if step >= total:
                done = True
                break

    ck = torch.load(f"{args.out}/best.pt")
    model.load_state_dict(ck["state"], strict=False)
    res, npz, fts = {}, {"label_names": np.array(labels)}, {}
    for s in ("valid", "test", "train"):
        if s == "train" and args.no_feats:
            continue
        p, f = predict(model, tok, ex[s], args.bs * 4, args.max_len, dev, want_feats=not args.no_feats)
        y = np.array([e["y"] for e in ex[s]])
        res[s] = score(y, p)
        npz[f"{s}_y"], npz[f"{s}_probs"] = y, p
        npz[f"{s}_uids"] = np.array([e["uid"] for e in ex[s]])
        if f is not None:
            fts[s] = f
    np.savez(f"{args.out}/probs.npz", **npz)
    if fts:
        np.savez(f"{args.out}/feats.npz", **{f"{s}_feats": v for s, v in fts.items()},
                 **{f"{s}_uids": npz[f"{s}_uids"] for s in fts})
    res["best_step"] = ck["step"]
    json.dump(res, open(f"{args.out}/summary.json", "w"), indent=1)
    print("FINAL", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
