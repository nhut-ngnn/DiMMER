"""LLM teacher for DiMMER: an open-weight LLM (QLoRA) classifies each utterance from the dialogue transcript plus the
audio / visual cues written in words (scripts/make_cues.py). Its soft labels are then distilled into DiMMER.

Cross-fitting (no utterance gets a soft label from a teacher that was trained on it):
  for k in 1..4: train on IEMOCAP sessions {1..4} - {k}, predict session k (train/valid of DiMMER) and session 5 (test)
  python scripts/llm_teacher.py train --data feats/iemocap4_rft_aft.pkl --manifest data/iemocap/iemocap.jsonl \
      --cues data/iemocap/cues.jsonl --train_sessions 2,3,4 --predict_sessions 1,5 --out feats/teacher4/fold1.npz
  python scripts/llm_teacher.py merge --data feats/iemocap4_rft_aft.pkl --folds feats/teacher4/fold*.npz \
      --out feats/iemocap4_rft_aft_teacher.pkl
merge: every utterance of sessions 1-4 takes the probabilities of the teacher that held its session out; session 5
takes the mean of the fold teachers. They are stored as dialogues[id]["teacher"] (N, C) in a copy of the pickle.
Context labels are never shown to the LLM: only the words, the speaker and the cues.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dimmer.data import load_features, session_of  # noqa: E402

NAMES = {"hap": "happy", "sad": "sad", "neu": "neutral", "ang": "angry", "exc": "excited", "fru": "frustrated"}


def build_examples(data, manifest, cues, sessions, past, future):
    man = {r["utt_id"]: r for r in (json.loads(l) for l in open(manifest))}
    cue = {r["utt_id"]: r for r in (json.loads(l) for l in open(cues))} if cues else {}
    labels = ", ".join(NAMES.get(n, n) for n in data["label_names"])
    ex = []
    for did in sorted(data["dialogues"]):
        if session_of(did) not in sessions:
            continue
        x = data["dialogues"][did]
        uids = x["utt_ids"]
        for i, (u, y) in enumerate(zip(uids, x["labels"])):
            if y < 0:
                continue
            lines = []
            for j in range(max(0, i - past), min(len(uids), i + future + 1)):
                r = man[uids[j]]
                c = cue.get(uids[j])
                cs = f" [voice: {c['audio_cue']}; face: {c['visual_cue']}]" if c else ""
                tag = ">>> TARGET " if j == i else ""
                lines.append(f'{tag}{r["speaker"]}: "{r["text"]}"{cs}')
            prompt = (f"Conversation from an acted dialogue (F and M are the two speakers):\n" + "\n".join(lines) +
                      f"\n\nWhich emotion does the speaker express in the TARGET utterance? "
                      f"Options: {labels}.\nAnswer:")
            ex.append({"utt_id": u, "dialogue_id": did, "prompt": prompt, "label": int(y)})
    return ex


def cmd_train(args):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig,
                              get_cosine_schedule_with_warmup)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data = load_features(args.data)
    C = len(data["label_names"])
    tr_s = [int(s) for s in args.train_sessions.split(",")]
    pr_s = [int(s) for s in args.predict_sessions.split(",")]
    assert not set(tr_s) & set(pr_s), "a predicted session must not be trained on"
    train = build_examples(data, args.manifest, args.cues, tr_s, args.past, args.future)
    pred = build_examples(data, args.manifest, args.cues, pr_s, args.past, args.future)
    print(f"train {len(train)} utterances (sessions {tr_s}) | predict {len(pred)} (sessions {pr_s})")
    print("example prompt:\n" + train[len(train) // 2]["prompt"])

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"   # the classification head reads the last token; left padding keeps it at -1
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=C, quantization_config=q,
                                                               torch_dtype=torch.bfloat16, device_map={"": 0})
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=args.lora_r, lora_alpha=2 * args.lora_r,
                                             lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj",
                                                                                "o_proj", "gate_proj", "up_proj",
                                                                                "down_proj"]))
    model.print_trainable_parameters()

    def enc(batch):
        e = tok([b["prompt"] for b in batch], padding=True, truncation=True, max_length=args.max_len,
                return_tensors="pt")
        return {k: v.cuda() for k, v in e.items()}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(train) / (args.batch * args.accum)) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    model.train()
    t0, step = time.time(), 0
    for ep in range(args.epochs):
        random.shuffle(train)
        batches = [train[k:k + args.batch] for k in range(0, len(train), args.batch)]
        run = 0.0
        for bi, b in enumerate(batches):
            y = torch.tensor([x["label"] for x in b]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc(b)).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, y) / args.accum
            loss.backward()
            run += float(loss) * args.accum
            if (bi + 1) % args.accum == 0 or bi + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 20 == 0:
                    print(f"ep {ep + 1} step {step}/{steps} loss {run / (bi + 1):.4f} | {time.time() - t0:.0f}s",
                          flush=True)

    model.eval()
    probs = []
    with torch.no_grad():
        for k in range(0, len(pred), args.batch * 2):
            b = pred[k:k + args.batch * 2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs.append(model(**enc(b)).logits.float().softmax(-1).cpu().numpy())
    P = np.concatenate(probs)
    y = np.array([x["label"] for x in pred])
    ses = np.array([session_of(x["dialogue_id"]) for x in pred])
    for s in pr_s:
        m = ses == s
        print(f"teacher on session {s}: WA {100 * accuracy_score(y[m], P[m].argmax(1)):.2f} "
              f"WF1 {100 * f1_score(y[m], P[m].argmax(1), average='weighted'):.2f} ({m.sum()} utt.)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, utt_ids=np.array([x["utt_id"] for x in pred]), probs=P, labels=y, sessions=ses,
             train_sessions=np.array(tr_s), args=json.dumps(vars(args)))
    print(f"saved {args.out} | {time.time() - t0:.0f}s")


def cmd_merge(args):
    import pickle
    from sklearn.metrics import f1_score
    data = load_features(args.data)
    own, test = {}, {}
    for f in args.folds:
        z = np.load(f)
        trs = set(z["train_sessions"].tolist())
        for u, p, s in zip(z["utt_ids"], z["probs"], z["sessions"]):
            if s == args.test_session:
                test.setdefault(str(u), []).append(p)
            else:
                assert s not in trs
                own[str(u)] = p
    C = len(data["label_names"])
    miss = 0
    ys, ps = [], []
    for did, x in data["dialogues"].items():
        T = np.full((len(x["labels"]), C), 1.0 / C, dtype=np.float32)
        for i, u in enumerate(x["utt_ids"]):
            if session_of(did) == args.test_session:
                if u in test:
                    T[i] = np.mean(test[u], 0)
                    ys.append(x["labels"][i]); ps.append(T[i])
                elif x["labels"][i] >= 0:
                    miss += 1
            elif u in own:
                T[i] = own[u]
            elif x["labels"][i] >= 0:
                miss += 1
        x["teacher"] = T
    assert miss == 0, f"{miss} labelled utterances without a teacher prediction"
    if ys:
        print(f"teacher (mean of {len(args.folds)} folds) on session {args.test_session}: WF1 "
              f"{100 * f1_score(ys, np.array(ps).argmax(1), average='weighted'):.2f}")
    pickle.dump(data, open(args.out, "wb"))
    print(f"saved {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--manifest", required=True)
    t.add_argument("--cues", default="", help="cue jsonl ('' = transcript only)")
    t.add_argument("--train_sessions", required=True)
    t.add_argument("--predict_sessions", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    t.add_argument("--past", type=int, default=8)
    t.add_argument("--future", type=int, default=4)
    t.add_argument("--max_len", type=int, default=768)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--lora_r", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("merge")
    m.add_argument("--data", required=True)
    m.add_argument("--folds", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--test_session", type=int, default=5)
    args = ap.parse_args()
    {"train": cmd_train, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
