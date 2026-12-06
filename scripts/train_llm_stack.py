"""Train the LLM stage of DiMMER-LLM on cross-fitted DiMMER predictions (scripts/crossfit_dimmer.py).

  python scripts/train_llm_stack.py --data feats/iemocap4_cf_seed0.pkl --manifest data/iemocap/iemocap.jsonl \
      --llm Qwen/Qwen2.5-1.5B-Instruct --seed 0 --tag stack15 --out_dir runs/llm

Training dialogues carry out-of-fold DiMMER probabilities (real mistakes to correct); valid / test dialogues carry
the full DiMMER model's probabilities, exactly as at deployment. Epoch selection on valid WF1; summary.json in the
format of scripts/summarize_runs.py; last.pt every epoch for --resume.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dimmer.data import load_features, loso_ids, split_ids  # noqa: E402
from dimmer.llm_fusion import LLMStacker  # noqa: E402

NAMES = {"hap": "happy", "sad": "sad", "neu": "neutral", "ang": "angry", "exc": "excited", "fru": "frustrated"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--manifest")
    ap.add_argument("--dataset", default="iemocap")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4, help="soft tokens, [EMO], head")
    ap.add_argument("--lr_llm", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max_utt_tokens", type=int, default=64)
    ap.add_argument("--loso_session", type=int, default=5)
    ap.add_argument("--valid_ratio", type=float, default=0.1)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_dir", default="runs/llm")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    if args.resume:
        saved = json.load(open(os.path.join(args.resume, "config.json")))["args"]
        args = argparse.Namespace(**{**saved, "resume": args.resume, "epochs": args.epochs})
    assert args.data and args.manifest

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = torch.device("cuda")
    data = load_features(args.data)
    D = data["dialogues"]
    assert all("dimmer_probs" in x for x in D.values()), "run scripts/crossfit_dimmer.py collect first"
    man = {r["utt_id"]: r for r in (json.loads(l) for l in open(args.manifest))}
    if args.dataset == "iemocap" and args.loso_session > 0:
        tr_ids, va_ids, te_ids = loso_ids(D, args.loso_session, args.valid_ratio, args.split_seed)
    else:
        tr_ids, va_ids, te_ids = split_ids(data, args.valid_ratio, args.split_seed)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.llm)
    kw = dict(torch_dtype=torch.bfloat16, device_map={"": 0})
    if args.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    llm = AutoModel.from_pretrained(args.llm, **kw)
    llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    llm = get_peft_model(llm, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                         "up_proj", "down_proj"]))
    heads = tuple(next(iter(D.values()))["dimmer_probs"].keys())
    model = LLMStacker(llm, tok, [NAMES.get(n, n) for n in data["label_names"]], len(data["label_names"]),
                       heads=heads, max_utt_tokens=args.max_utt_tokens)
    model.soft.to(dev); model.head.to(dev); model.emo.data = model.emo.data.to(dev)

    llm_params = [p for p in model.llm.parameters() if p.requires_grad]
    ids_llm = {id(p) for p in llm_params}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in ids_llm]
    opt = torch.optim.AdamW([{"params": other, "lr": args.lr}, {"params": llm_params, "lr": args.lr_llm}])
    steps = args.epochs * ((len(tr_ids) + args.accum - 1) // args.accum)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))

    def inputs(did):
        x = D[did]
        uids = x["utt_ids"]
        probs = {h: torch.as_tensor(v, device=dev) for h, v in x["dimmer_probs"].items()}
        return probs, [man[u]["text"] for u in uids], [str(man[u]["speaker"]) for u in uids], \
            torch.as_tensor(x["labels"], device=dev)

    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        ys, ps, p0 = [], [], []
        for did in ids:
            probs, t, s, y = inputs(did)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(probs, t, s)
            ok = y >= 0
            ys.append(y[ok].cpu()); ps.append(z[ok].argmax(-1).cpu()); p0.append(probs["x"][ok].argmax(-1).cpu())
        y, p, q = torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(p0).numpy()
        return {"wa": 100 * accuracy_score(y, p), "ua": 100 * balanced_accuracy_score(y, p),
                "wf1": 100 * f1_score(y, p, average="weighted"), "dimmer_wf1": 100 * f1_score(y, q, average="weighted")}

    trainable = lambda: {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}  # noqa: E731
    start, best, log = 1, None, []
    if args.resume:
        run = args.resume
        ck = torch.load(os.path.join(run, "last.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["trainable"], strict=False)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"]); torch.set_rng_state(ck["rng"]["torch"])
    else:
        name = "_".join(x for x in (args.dataset, args.tag, f"seed{args.seed}", time.strftime("%Y%m%d-%H%M%S")) if x)
        run = os.path.join(args.out_dir, name)
        os.makedirs(run, exist_ok=True)
        json.dump({"args": vars(args)}, open(f"{run}/config.json", "w"), indent=2)
    if start == 1:
        v0, t0_ = evaluate(va_ids), evaluate(te_ids)
        print(f"before training (= DiMMER): valid WF1 {v0['wf1']:.2f} | test WF1 {t0_['wf1']:.2f}", flush=True)

    order = list(tr_ids)
    for ep in range(start, args.epochs + 1):
        model.train()
        random.shuffle(order)
        t0, tot, n = time.time(), 0.0, 0
        opt.zero_grad()
        for k, did in enumerate(order):
            probs, t, s, y = inputs(did)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(probs, t, s)
            ok = y >= 0
            loss = F.cross_entropy(z[ok].float(), y[ok])
            (loss / args.accum).backward()
            tot += loss.item(); n += 1
            if (k + 1) % args.accum == 0 or k + 1 == len(order):
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        va, te = evaluate(va_ids), evaluate(te_ids)
        if best is None or va["wf1"] > best["select_wf1"]:
            best = {"best_epoch": ep, "select": "wf1", "select_wf1": va["wf1"], "valid": va, "test": te}
            torch.save(trainable(), f"{run}/best.pt")
        log.append({"epoch": ep, "loss": tot / n, "valid": va, "test": te})
        print(f"ep {ep:2d} | loss {tot / n:.4f} | valid WF1 {va['wf1']:.2f} | test WF1 {te['wf1']:.2f} | "
              f"best ep {best['best_epoch']} (test {best['test']['wf1']:.2f}) | {time.time() - t0:.0f}s", flush=True)
        ck = {"epoch": ep, "trainable": trainable(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "best": best, "log": log,
              "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}}
        torch.save(ck, f"{run}/last.tmp"); os.replace(f"{run}/last.tmp", f"{run}/last.pt")
    json.dump(log, open(f"{run}/log.json", "w"))
    json.dump(best, open(f"{run}/summary.json", "w"), indent=2)
    print(f"best by valid WF1: epoch {best['best_epoch']} | test WA {best['test']['wa']:.2f} "
          f"UA {best['test']['ua']:.2f} WF1 {best['test']['wf1']:.2f} (DiMMER alone {best['test']['dimmer_wf1']:.2f})"
          f" -> {run}")


if __name__ == "__main__":
    main()
