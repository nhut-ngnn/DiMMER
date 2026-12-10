"""LLM emotion classifier (optionally multimodal: --av adds audio / visual soft tokens of the target utterance) for conversations (InstructERC-style context prompt, LoRA, classification head).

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


WORDS = {"hap": "happy", "sad": "sad", "neu": "neutral", "ang": "angry", "exc": "excited", "fru": "frustrated"}


def build_examples(data, manifest, split_ids, ctx_prev, ctx_next, label_names, max_chars=300):
    rows = defaultdict(dict)
    for line in open(manifest):
        r = json.loads(line)
        rows[r["dialogue_id"]][r["utt_id"]] = r
    names = ", ".join(WORDS.get(n, n) for n in label_names)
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
                      f"(\"{u['text'].strip()[:max_chars]}\")? Options: {names}.")
            ex.append({"uid": dlg["utt_ids"][t], "prompt": prompt, "y": y,
                       "a": np.asarray(dlg["audio"][t], np.float32), "v": np.asarray(dlg["visual"][t], np.float32)})
    return ex


class Clf(nn.Module):
    """Prompt tokens (left padded) + optional [audio][visual] soft tokens of the target utterance + fixed suffix."""

    def __init__(self, lm, n_cls, suffix_ids, d_a=0, d_v=0, mod_drop=0.0):
        super().__init__()
        self.lm = lm
        h = lm.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, n_cls))
        self.register_buffer("suffix", torch.tensor(suffix_ids, dtype=torch.long), persistent=False)
        mk = lambda d: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, h))
        self.proj = nn.ModuleDict({k: mk(d) for k, d in (("a", d_a), ("v", d_v)) if d})
        self.null = nn.ParameterDict({k: nn.Parameter(torch.zeros(h)) for k in self.proj})
        self.mod_drop = mod_drop

    def forward(self, ids, att, av=None):
        emb = self.lm.get_input_embeddings()
        B = ids.shape[0]
        parts, masks = [emb(ids)], [att]
        scale = parts[0].detach().float().norm(dim=-1).mean()
        for k in self.proj:
            x = self.proj[k](av[k]).float()
            x = x / (x.norm(dim=-1, keepdim=True) + 1e-6) * scale
            if self.training and self.mod_drop > 0:
                keep = (torch.rand(B, 1, device=x.device) > self.mod_drop).float()
                x = keep * x + (1 - keep) * self.null[k].float()
            parts.append(x.to(parts[0].dtype)[:, None])
            masks.append(att.new_ones(B, 1))
        parts.append(emb(self.suffix)[None].expand(B, -1, -1))
        masks.append(att.new_ones(B, len(self.suffix)))
        out = self.lm(inputs_embeds=torch.cat(parts, 1), attention_mask=torch.cat(masks, 1),
                      output_hidden_states=False, use_cache=False, return_dict=True)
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
    av = {k: torch.from_numpy(np.stack([ex[i][k] for i in b])).to(dev) for k in ("a", "v")}
    return enc["input_ids"].to(dev), enc["attention_mask"].to(dev), av


@torch.no_grad()
def predict(model, tok, ex, bs, max_len, dev, want_feats=False):
    model.eval()
    probs = np.zeros((len(ex), model.head[1].out_features), np.float32)
    feats = None
    for b in batches(ex, bs, False, None):
        ids, att, av = encode(tok, ex, b, max_len, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, h = model(ids, att, av)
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
    ap.add_argument("--fold", type=int, default=-1,
                    help="cross-fitting: train on the train dialogues outside fold k (of --n_folds) and write features / "
                         "probabilities of the held-out fold's dialogues (saved under the 'train' keys)")
    ap.add_argument("--n_folds", type=int, default=4)
    ap.add_argument("--loso_session", type=int, default=0,
                    help="IEMOCAP: test = this session, train / valid = the other sessions (same draw as train.py); "
                         "with --fold k the held-out fold is session k (all its train and valid dialogues)")
    ap.add_argument("--av", action="store_true", help="Qwen as the multimodal learner: audio + visual soft tokens")
    ap.add_argument("--mod_drop", type=float, default=0.1, help="soft-token dropout (replaced by a learned null)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/config.json", "w"), indent=1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda"

    data = pickle.load(open(args.data, "rb"))
    sp = data["splits"]
    labels = list(data["label_names"])
    if args.loso_session > 0:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from dimmer.data import loso_ids, session_of
        tr, va, te = loso_ids(data["dialogues"], args.loso_session, 0.1, 0)
        split = {"train": tr, "valid": va, "test": te}
        if args.fold >= 0:
            split["held"] = [d for d in tr + va if session_of(d) == args.fold]
            split["train"] = [d for d in tr if session_of(d) != args.fold]
            split["valid"] = [d for d in va if session_of(d) != args.fold]
    else:
        split = {s: list(sp[s]) for s in ("train", "valid", "test")}
    if args.fold >= 0 and args.loso_session <= 0:
        ids = sorted(split["train"])
        random.Random(1234).shuffle(ids)
        held = set(ids[args.fold::args.n_folds])
        split["held"] = [d for d in split["train"] if d in held]
        split["train"] = [d for d in split["train"] if d not in held]
    ex = {s: build_examples(data, args.manifest, v, args.ctx_prev, args.ctx_next, labels) for s, v in split.items()}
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
    suffix = tok("\nAnswer:", add_special_tokens=False)["input_ids"]
    dims = data["dims"]
    model = Clf(lm, len(labels), suffix, d_a=dims["audio"] if args.av else 0, d_v=dims["visual"] if args.av else 0,
                mod_drop=args.mod_drop).to(dev)
    model.head.to(torch.float32); model.proj.to(torch.float32); model.null.to(torch.float32)
    lora_p = [p for n, p in model.lm.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": args.lr},
                             {"params": list(model.head.parameters()) + list(model.proj.parameters())
                              + list(model.null.parameters()), "lr": args.lr_head}], weight_decay=0.0)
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
            ids, att, av = encode(tok, ex["train"], b, args.max_len, dev)
            y = torch.tensor([ex["train"][k]["y"] for k in b], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model(ids, att, av)
            loss = F.cross_entropy(z.float(), y) / args.accum
            loss.backward()
            run_loss += loss.item()
            if (i + 1) % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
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
                          if "lora_" in k or k.split(".")[0] in ("head", "proj", "null")}
                    torch.save({"state": sd, "step": step, "valid": s}, f"{args.out}/best.pt")
                json.dump(log, open(f"{args.out}/log.json", "w"), indent=1)
            if step >= total:
                done = True
                break

    ck = torch.load(f"{args.out}/best.pt")
    model.load_state_dict(ck["state"], strict=False)
    res, npz, fts = {}, {"label_names": np.array(labels)}, {}
    out_splits = ("valid", "held") if args.fold >= 0 else ("valid", "test", "train")
    for s in out_splits:
        if s == "train" and args.no_feats:
            continue
        p, f = predict(model, tok, ex[s], args.bs * 4, args.max_len, dev, want_feats=not args.no_feats)
        y = np.array([e["y"] for e in ex[s]])
        k = "train" if s == "held" else s          # held-out fold = cross-fitted train rows
        res[k] = score(y, p)
        npz[f"{k}_y"], npz[f"{k}_probs"] = y, p
        npz[f"{k}_uids"] = np.array([e["uid"] for e in ex[s]])
        if f is not None and (args.fold < 0 or s == "held"):
            fts[k] = f
    np.savez(f"{args.out}/probs.npz", **npz)
    if fts:
        np.savez(f"{args.out}/feats.npz", **{f"{s}_feats": v for s, v in fts.items()},
                 **{f"{s}_uids": npz[f"{s}_uids"] for s in fts})
    res["best_step"] = ck["step"]
    json.dump(res, open(f"{args.out}/summary.json", "w"), indent=1)
    print("FINAL", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
