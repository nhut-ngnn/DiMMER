"""Train DiMMER-LLM (dimmer/llm_fusion.py): DiMMER's Bi-Mamba branches + an open-weight LLM (LoRA) as the fusion learner.

  python scripts/train_llm.py --data feats/iemocap4_rft_aft.pkl --manifest data/iemocap/iemocap.jsonl \
      --dataset iemocap --llm Qwen/Qwen2.5-1.5B-Instruct --seed 0 --tag llm15 --out_dir runs/llm

Same split, loss, epoch selection (best valid WF1) and summary format as scripts/train.py. One dialogue per step
(gradient accumulation over --accum dialogues). --load_4bit for 7B models on a 24 GB GPU.
last.pt (trainable weights + optimizer, every epoch) allows --resume <run dir>.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dimmer import PRESETS, DiMMER, DiMMERConfig, dimmer_loss  # noqa: E402
from dimmer.data import DialogueDataset, collate, load_features, loso_ids, split_ids  # noqa: E402
from dimmer.llm_fusion import DiMMERLLM  # noqa: E402

NAMES = {"hap": "happy", "sad": "sad", "neu": "neutral", "ang": "angry", "exc": "excited", "fru": "frustrated"}


def build_llm(args):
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
    llm.print_trainable_parameters()
    return llm, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--manifest")
    ap.add_argument("--dataset", default="iemocap", choices=list(PRESETS))
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--init_dimmer", default="",
                    help="best.pt of a trained DiMMER (scripts/train.py) to start the branches and MCAF from; "
                         "a directory is searched for <dataset>_<tag>_seed<seed>_*/best.pt with --init_tag")
    ap.add_argument("--init_tag", default="")
    ap.add_argument("--freeze_dimmer", action="store_true", help="train only the LLM (LoRA), soft tokens and head")
    ap.add_argument("--residual", action="store_true",
                    help="keep DiMMER's MCAF fusion; the LLM adds a correction to its logits (zero-initialised)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4, help="DiMMER branches, soft tokens, head")
    ap.add_argument("--lr_llm", type=float, default=1e-4, help="LoRA weights")
    ap.add_argument("--accum", type=int, default=4, help="dialogues per optimizer step")
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--d_state", type=int, default=64)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--input_dropout", type=float, default=0.3)
    ap.add_argument("--max_utt_tokens", type=int, default=64)
    ap.add_argument("--loso_session", type=int, default=5)
    ap.add_argument("--valid_ratio", type=float, default=0.1)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_dir", default="runs/llm")
    ap.add_argument("--resume", default=None, help="run directory to continue (reads its config.json and last.pt)")
    args = ap.parse_args()
    if args.resume:
        saved = json.load(open(os.path.join(args.resume, "config.json")))["args"]
        keep = {"resume": args.resume, "epochs": args.epochs}
        args = argparse.Namespace(**{"residual": False, **saved, **keep})
    assert args.data and args.manifest, "--data and --manifest are required"

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = torch.device("cuda")
    data = load_features(args.data)
    man = {r["utt_id"]: r for r in (json.loads(l) for l in open(args.manifest))}
    if args.dataset == "iemocap" and args.loso_session > 0:
        tr_ids, va_ids, te_ids = loso_ids(data["dialogues"], args.loso_session, args.valid_ratio, args.split_seed)
    else:
        tr_ids, va_ids, te_ids = split_ids(data, args.valid_ratio, args.split_seed)
    preset = PRESETS[args.dataset]
    mcfg = dict(preset["model"])
    mcfg.update(d_text=data["dims"]["text"], d_audio=data["dims"]["audio"], d_visual=data["dims"]["visual"],
                d_model=args.d_model, d_ffn=args.d_model, d_state=args.d_state, use_mcaf=args.residual,
                input_dropout=args.input_dropout, n_classes=len(data["label_names"]))
    mcfg["n_speakers"] = max(1 + int(max(max(d["speakers"]) for d in data["dialogues"].values())),
                             mcfg.get("n_speakers", 1))
    mcfg["max_len"] = max(512, int(max(len(d["labels"]) for d in data["dialogues"].values())))
    if args.dropout is not None:
        mcfg["dropout"] = args.dropout
    if args.init_dimmer:
        import glob
        path = args.init_dimmer
        if os.path.isdir(path):
            hits = sorted(glob.glob(os.path.join(path, f"{args.dataset}_{args.init_tag}_seed{args.seed}_*", "best.pt")))
            assert len(hits) == 1, hits
            path = hits[0]
        ck = torch.load(path, map_location="cpu", weights_only=False)
        mcfg = dict(ck["cfg"])               # same architecture as the trained model
        args.init_dimmer = path
    dimmer = DiMMER(DiMMERConfig(**mcfg)).to(dev)
    if args.init_dimmer:
        dimmer.load_state_dict(ck["model"])
        print(f"DiMMER initialised from {path}")
    if args.freeze_dimmer:
        for p in dimmer.parameters():
            p.requires_grad_(False)
    llm, tok = build_llm(args)
    model = DiMMERLLM(dimmer, llm, tok, [NAMES.get(n, n) for n in data["label_names"]], args.max_utt_tokens,
                      residual=args.residual)
    model.soft.to(dev); model.head.to(dev); model.emo.data = model.emo.data.to(dev)
    tr = preset["train"]

    llm_params = [p for p in model.llm.parameters() if p.requires_grad]
    llm_ids = {id(p) for p in llm_params}
    other = [p for n, p in model.named_parameters() if p.requires_grad and id(p) not in llm_ids]
    opt = torch.optim.AdamW([{"params": other, "lr": args.lr}, {"params": llm_params, "lr": args.lr_llm}],
                            weight_decay=0.0)
    steps = args.epochs * ((len(tr_ids) + args.accum - 1) // args.accum)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))

    def text_of(did):
        uids = data["dialogues"][did]["utt_ids"]
        return [man[u]["text"] for u in uids], [str(man[u]["speaker"]) for u in uids]

    def batch(did):
        b = collate([DialogueDataset(data, [did])[0]])
        return {k: v.to(dev) for k, v in b.items()}

    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        ys, ps = [], []
        for did in ids:
            b = batch(did)
            t, s = text_of(did)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"], t, s)
            ok = b["mask"] & (b["labels"] >= 0)
            ys.append(b["labels"][ok].cpu()); ps.append(lg["x"][ok].float().softmax(-1).cpu())
        y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy().argmax(1)
        return {"wa": 100 * accuracy_score(y, p), "ua": 100 * balanced_accuracy_score(y, p),
                "wf1": 100 * f1_score(y, p, average="weighted")}

    trainable = lambda: {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}  # noqa: E731
    start, best, log = 1, None, []
    if args.resume:
        run = args.resume
        ck = torch.load(os.path.join(run, "last.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["trainable"], strict=False)
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"]); torch.set_rng_state(ck["rng"]["torch"])
        print(f"resumed {run} after epoch {ck['epoch']}")
    else:
        name = "_".join(x for x in (args.dataset, args.tag, f"seed{args.seed}", time.strftime("%Y%m%d-%H%M%S")) if x)
        run = os.path.join(args.out_dir, name)
        os.makedirs(run, exist_ok=True)
        json.dump({"args": vars(args), "model": mcfg}, open(f"{run}/config.json", "w"), indent=2)
    print(f"run {run} | train/valid/test dialogues {len(tr_ids)}/{len(va_ids)}/{len(te_ids)}")

    order = list(tr_ids)
    for ep in range(start, args.epochs + 1):
        model.train()
        if args.freeze_dimmer:
            model.dimmer.eval()          # frozen: no dropout noise in the pretrained branches
        random.shuffle(order)
        t0, tot = time.time(), 0.0
        opt.zero_grad()
        for k, did in enumerate(order):
            b = batch(did)
            t, s = text_of(did)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"], t, s)
            loss, _ = dimmer_loss({h: v.float() for h, v in lg.items()}, b["labels"], b["mask"],
                                  tau=tr["tau"], lambdas=tr["lambdas"])
            (loss / args.accum).backward()
            tot += float(loss)
            if (k + 1) % args.accum == 0 or k + 1 == len(order):
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        va, te = evaluate(va_ids), evaluate(te_ids)
        if best is None or va["wf1"] > best["select_wf1"]:
            best = {"best_epoch": ep, "select": "wf1", "select_wf1": va["wf1"], "valid": va, "test": te}
            torch.save(trainable(), f"{run}/best.pt")
        log.append({"epoch": ep, "loss": tot / len(order), "valid": va, "test": te})
        print(f"ep {ep:2d} | loss {tot / len(order):.4f} | valid WF1 {va['wf1']:.2f} | test WF1 {te['wf1']:.2f} | "
              f"best ep {best['best_epoch']} (test {best['test']['wf1']:.2f}) | {time.time() - t0:.0f}s", flush=True)
        ck = {"epoch": ep, "trainable": trainable(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "best": best, "log": log,
              "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}}
        torch.save(ck, f"{run}/last.tmp"); os.replace(f"{run}/last.tmp", f"{run}/last.pt")
    json.dump(log, open(f"{run}/log.json", "w"))
    json.dump(best, open(f"{run}/summary.json", "w"), indent=2)
    print(f"best by valid WF1: epoch {best['best_epoch']} | test WA {best['test']['wa']:.2f} "
          f"UA {best['test']['ua']:.2f} WF1 {best['test']['wf1']:.2f} -> {run}")


if __name__ == "__main__":
    main()
