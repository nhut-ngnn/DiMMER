"""Fine-tune a text encoder on the TRAIN utterances, then use it as the text feature extractor.

The paper fine-tunes RoBERTa-Large at utterance level (COSMIC) before extracting text features;
frozen BERT/RoBERTa features are much weaker (IEMOCAP linear probe: ~45 WF1).

Each utterance is encoded with its dialogue context, speaker-tagged (EmoBERTa-style):
  <s> F: past_k ... M: past_1 </s></s> F: target </s></s> M: future_1 ... </s>
filling --max_length tokens with the nearest past / future utterances. The model is selected on
the "valid" dialogues of the manifest (same draw as train.py --loso_session 0), so valid/test labels are
never trained on. --loso_session N splits by session instead, like train.py (test = session N, valid drawn
from the other sessions).

The output is a copy of --base_feats (written by extract_features.py) with the text features
replaced by the <s> embedding of the fine-tuned model; audio / visual features are kept.

  python scripts/finetune_text.py --manifest data/iemocap/iemocap.jsonl --labels hap,sad,neu,ang,exc,fru \
      --base_feats feats/iemocap.pkl --out feats/iemocap_rft.pkl --model roberta-large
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bissm_cl.data import loso_ids, split_ids  # noqa: E402


class LoRALinear(torch.nn.Module):
    """y = W x + B A x * alpha / r with W frozen; B starts at 0, so training starts from the pretrained model."""

    def __init__(self, base: torch.nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features) * 0.02)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def build_inputs(dialogs: dict, tok, max_length: int, past: int, future: int):
    """Token ids per utterance (in manifest order): target + as much nearby context as fits."""
    sep = [tok.sep_token_id]
    bos, eos = [tok.cls_token_id], [tok.sep_token_id]
    out = {}
    for did, utts in dialogs.items():
        ids = [tok(f"{u['speaker']}: {u['text']}", add_special_tokens=False)["input_ids"] for u in utts]
        for i, u in enumerate(utts):
            tgt = ids[i][: max_length - 6]
            budget = max_length - len(tgt) - 6
            p, f = [], []
            for k in range(1, max(past, future) + 1):
                if k <= past and i - k >= 0 and len(ids[i - k]) <= budget:
                    p = ids[i - k] + p
                    budget -= len(ids[i - k])
                if k <= future and i + k < len(utts) and len(ids[i + k]) <= budget:
                    f = f + ids[i + k]
                    budget -= len(ids[i + k])
            out[u["utt_id"]] = bos + p + sep + sep + tgt + sep + sep + f + eos
    return out


def batches(keys, inputs, labels, bs, shuffle, pad_id):
    keys = list(keys)
    if shuffle:
        random.shuffle(keys)
    for i in range(0, len(keys), bs):
        ks = keys[i: i + bs]
        L = max(len(inputs[k]) for k in ks)
        ids = torch.full((len(ks), L), pad_id, dtype=torch.long)
        att = torch.zeros(len(ks), L, dtype=torch.long)
        for j, k in enumerate(ks):
            ids[j, : len(inputs[k])] = torch.tensor(inputs[k])
            att[j, : len(inputs[k])] = 1
        yield ks, ids, att, torch.tensor([labels[k] for k in ks])


@torch.no_grad()
def run(model, keys, inputs, labels, bs, pad_id, dev, desc):
    """-> (predictions, <s> embeddings of the last layer) for keys, in order."""
    model.eval()
    preds, embs = [], []
    for _, ids, att, _ in tqdm(list(batches(keys, inputs, labels, bs, False, pad_id)), desc=desc, leave=False):
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            o = model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True)
        preds.append(o.logits.argmax(-1).cpu())
        embs.append(o.hidden_states[-1][:, 0].float().cpu())
    return torch.cat(preds).numpy(), torch.cat(embs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--labels", required=True, help="comma-separated label names (same order as extract_features)")
    ap.add_argument("--base_feats", required=True, help="pickle from extract_features.py (audio/visual are kept)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="roberta-large")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--past", type=int, default=8, help="max past utterances in the context")
    ap.add_argument("--future", type=int, default=8, help="max future utterances in the context")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--freeze_layers", type=int, default=0,
                    help="freeze the embeddings and the first N encoder layers (less GPU memory)")
    ap.add_argument("--lora_r", type=int, default=0,
                    help="> 0: freeze the whole encoder and train rank-r LoRA adapters on the attention "
                         "q/k/v/output projections + the classifier (~2 GB of GPU memory for roberta-large)")
    ap.add_argument("--valid_ratio", type=float, default=0.1)
    ap.add_argument("--loso_session", type=int, default=0,
                    help="IEMOCAP: test on this session, train/valid on the others (0 = manifest split)")
    ap.add_argument("--seed", type=int, default=0, help="model init / data order")
    ap.add_argument("--split_seed", type=int, default=0, help="draw of the valid dialogues (as train.py)")
    ap.add_argument("--save_model", default=None, help="optional dir to save the fine-tuned model")
    ap.add_argument("--export_only", action="store_true",
                    help="--model is a dir written by --save_model: skip training, evaluate test, export features")
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_names = args.labels.split(",")
    lab2id = {n: i for i, n in enumerate(label_names)}

    dialogs = {}
    for line in open(args.manifest, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            dialogs.setdefault(r["dialogue_id"], []).append(r)
    for d in dialogs.values():
        d.sort(key=lambda r: r["index"])
    sp = {}
    for did, utts in dialogs.items():
        sp.setdefault(utts[0]["split"], []).append(did)
    if args.loso_session > 0:
        train_d, valid_d, test_d = loso_ids(dialogs, args.loso_session, args.valid_ratio, args.split_seed)
    else:
        train_d, valid_d, test_d = split_ids({"splits": sp}, args.valid_ratio, args.split_seed)
    print(f"dialogues train/valid/test = {len(train_d)}/{len(valid_d)}/{len(test_d)}")

    utt = lambda ds: [u["utt_id"] for d in ds for u in dialogs[d]]  # noqa: E731
    labels = {u["utt_id"]: lab2id.get(u.get("label"), -1) for us in dialogs.values() for u in us}
    tr_keys = [k for k in utt(train_d) if labels[k] >= 0]
    va_keys = [k for k in utt(valid_d) if labels[k] >= 0]
    te_keys = [k for k in utt(test_d) if labels[k] >= 0]

    tok = AutoTokenizer.from_pretrained(args.model)
    inputs = build_inputs(dialogs, tok, args.max_length, args.past, args.future)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(label_names)).to(dev)
    model.gradient_checkpointing_enable()
    if args.freeze_layers:
        base = getattr(model, model.base_model_prefix)
        for m in [base.embeddings, *base.encoder.layer[: args.freeze_layers]]:
            m.requires_grad_(False)
            if dev.type == "cuda":
                m.half()   # runs in fp16 under autocast anyway: halve its memory
        model.enable_input_require_grads()  # else the checkpointed layers above get no gradient
    if args.lora_r:
        base = getattr(model, model.base_model_prefix)
        base.requires_grad_(False)
        if dev.type == "cuda":
            base.half()
        for layer in base.encoder.layer:
            att = layer.attention
            for parent, name in ((att.self, "query"), (att.self, "key"), (att.self, "value"), (att.output, "dense")):
                setattr(parent, name, LoRALinear(getattr(parent, name), args.lora_r, 2 * args.lora_r).to(dev))
        model.enable_input_require_grads()
        print(f"LoRA r={args.lora_r}: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M "
              f"trainable parameters")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    n_steps = args.epochs * ((len(tr_keys) + args.batch_size - 1) // args.batch_size) // args.grad_accum
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * n_steps), n_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")

    best, best_state = -1.0, None
    for ep in range(1, (0 if args.export_only else args.epochs) + 1):
        model.train()
        pbar = tqdm(list(batches(tr_keys, inputs, labels, args.batch_size, True, tok.pad_token_id)),
                    desc=f"finetune ep {ep}", leave=False)
        for step, (_, ids, att, y) in enumerate(pbar, 1):
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=y.to(dev)).loss
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(pbar):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        p, _ = run(model, va_keys, inputs, labels, 2 * args.batch_size, tok.pad_token_id, dev, "valid")
        y = [labels[k] for k in va_keys]
        wf1 = 100 * f1_score(y, p, average="weighted")
        tqdm.write(f"ep {ep} | valid WA {100 * accuracy_score(y, p):.2f} UA {100 * balanced_accuracy_score(y, p):.2f} "
                   f"WF1 {wf1:.2f}")
        if wf1 > best:
            best, best_state = wf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    p, _ = run(model, te_keys, inputs, labels, 2 * args.batch_size, tok.pad_token_id, dev, "test")
    y = [labels[k] for k in te_keys]
    print(f"text-only (best valid wf1 {best:.2f}): test WA {100 * accuracy_score(y, p):.2f} "
          f"UA {100 * balanced_accuracy_score(y, p):.2f} "
          f"WF1 {100 * f1_score(y, p, average='weighted'):.2f}")
    if args.save_model and not args.export_only:
        model.save_pretrained(args.save_model); tok.save_pretrained(args.save_model)

    # replace the text features of the base pickle
    with open(args.base_feats, "rb") as f:
        data = pickle.load(f)
    all_keys = [k for us in dialogs.values() for k in (u["utt_id"] for u in us)]
    _, emb = run(model, all_keys, inputs, labels, 2 * args.batch_size, tok.pad_token_id, dev, "export")
    emb = dict(zip(all_keys, emb))
    out = copy.copy(data)
    out["dialogues"] = {did: {**d, "text": np.stack([emb[k] for k in d["utt_ids"]]).astype(np.float32)}
                        for did, d in data["dialogues"].items()}
    out["dims"] = {**data["dims"], "text": int(emb[all_keys[0]].shape[0])}
    out["encoders"] = {**data.get("encoders", {}), "text_finetune": vars(args)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print("saved", args.out, "| dims", out["dims"])


if __name__ == "__main__":
    main()
