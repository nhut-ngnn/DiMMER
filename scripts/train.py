"""Train / evaluate BiSSM-CL on pre-extracted features.

  python scripts/train.py --data feats/iemocap_bert_w2v_clip.pkl --dataset iemocap --epochs 50
  # IEMOCAP is evaluated leave-one-session-out by default: test on session 5 only, train on sessions 1-4
  # with --valid_ratio of their dialogues held out for epoch selection
  # (--loso_session N for another fold, 0 = train/valid/test split of the features)
  python scripts/train.py --data feats/meld_bert_w2v_clip.pkl    --dataset meld    --epochs 50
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
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bissm_cl import PRESETS, BiSSMCL, BiSSMCLConfig, MultiOptimizer, bissm_cl_loss  # noqa: E402
from bissm_cl.data import DialogueDataset, collate, load_features, loso_ids, split_ids  # noqa: E402


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def to_dev(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, dev, label_names, desc="eval"):
    model.eval()
    ys, ps = [], []
    for b in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        b = to_dev(b, dev)
        logits = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"])
        valid = b["mask"] & (b["labels"] >= 0)
        ys.append(b["labels"][valid].cpu()); ps.append(logits["x"].argmax(-1)[valid].cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    res = {"acc": 100 * accuracy_score(y, p), "wf1": 100 * f1_score(y, p, average="weighted")}
    per = f1_score(y, p, average=None, labels=list(range(len(label_names))), zero_division=0)
    res["per_class_f1"] = {n: round(100 * float(v), 2) for n, v in zip(label_names, per)}
    res["report"] = classification_report(y, p, labels=list(range(len(label_names))),
                                          target_names=label_names, digits=4, zero_division=0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="iemocap", choices=list(PRESETS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10,
                    help="stop when the selection WF1 has not improved for this many epochs (0 = off)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--tau", type=float)
    ap.add_argument("--gammas", type=str, help="g1,g2,g3")
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--d_model", type=int, default=1024)
    ap.add_argument("--d_state", type=int, default=512)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--scheduler", default="none", choices=["none", "cosine", "step"])
    ap.add_argument("--optim_mode", default="independent", choices=["independent", "hybrid", "shared"])
    ap.add_argument("--kl_direction", default="paper", choices=["paper", "kd"])
    ap.add_argument("--no_detach_teacher", action="store_true")
    ap.add_argument("--ssm_backend", default="auto", choices=["auto", "torch", "cuda"])
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less GPU memory)")
    ap.add_argument("--paper_arch", action="store_true",
                    help="architecture exactly as written in the paper (no input LN, N(0,1) speaker "
                         "embedding, no MCAF residual); collapses to one class with frozen features")
    ap.add_argument("--loso_session", type=int, default=5,
                    help="IEMOCAP leave-one-session-out: test on this session only, train/valid on the "
                         "other sessions; 0 = use the train/valid/test split stored in the features")
    ap.add_argument("--valid_ratio", type=float, default=0.1,
                    help="fraction of the train dialogues held out as valid (LOSO, or features without "
                         "a 'valid' split)")
    ap.add_argument("--grad_clip", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="runs")
    args = ap.parse_args()

    preset = PRESETS[args.dataset]
    tr = dict(preset["train"])
    for k in ("batch_size", "lr", "tau"):
        if getattr(args, k) is not None:
            tr[k] = getattr(args, k)
    if args.gammas:
        tr["gammas"] = tuple(float(x) for x in args.gammas.split(","))

    seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_features(args.data)
    loso = args.dataset == "iemocap" and args.loso_session > 0
    if loso:
        train_ids, valid_ids, test_ids = loso_ids(data["dialogues"], args.loso_session, args.valid_ratio, args.seed)
    else:
        train_ids, valid_ids, test_ids = split_ids(data, args.valid_ratio, args.seed)

    mcfg = dict(preset["model"])
    mcfg.update(d_text=data["dims"]["text"], d_audio=data["dims"]["audio"],
                d_visual=data["dims"]["visual"], d_model=args.d_model, d_ffn=args.d_model,
                d_state=args.d_state, ssm_backend=args.ssm_backend, grad_ckpt=args.grad_ckpt,
                n_classes=len(data["label_names"]))
    n_spk = 1 + int(max(max(d["speakers"]) for d in data["dialogues"].values()))
    mcfg["n_speakers"] = max(n_spk, mcfg.get("n_speakers", 1))
    max_len = int(max(len(d["labels"]) for d in data["dialogues"].values()))
    mcfg["max_len"] = max(512, max_len)
    if args.dropout is not None:
        mcfg["dropout"] = args.dropout
    if args.paper_arch:
        mcfg.update(input_norm=False, spk_init_std=1.0, mcaf_residual=False)
    cfg = BiSSMCLConfig(**mcfg)

    model = BiSSMCL(cfg).to(dev)
    opt = MultiOptimizer(model, lr=tr["lr"], weight_decay=args.weight_decay,
                         scheduler=args.scheduler, epochs=args.epochs, mode=args.optim_mode)
    mk = lambda ids, sh: DataLoader(DialogueDataset(data, ids), batch_size=tr["batch_size"],  # noqa: E731
                                    shuffle=sh, collate_fn=collate)
    train_dl, valid_dl, test_dl = mk(train_ids, True), mk(valid_ids, False), mk(test_ids, False)

    run = os.path.join(args.out_dir, f"{args.dataset}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(run, exist_ok=True)
    json.dump({"model": cfg.to_dict(), "train": tr, "args": vars(args)}, open(f"{run}/config.json", "w"), indent=2)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | "
          f"dialogues train/valid/test = {len(train_ids)}/{len(valid_ids)}/{len(test_ids)}"
          + (f" (LOSO, test = session {args.loso_session})" if loso else "") + f" | device {dev}")

    best, log = {"wf1": -1}, []
    ep_bar = tqdm(range(1, args.epochs + 1), desc="epochs", unit="ep", dynamic_ncols=True)
    for ep in ep_bar:
        model.train()
        t0, tot, gn = time.time(), 0.0, None
        pbar = tqdm(train_dl, desc=f"train ep {ep}", leave=False, dynamic_ncols=True)
        for b in pbar:
            b = to_dev(b, dev)
            logits = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"])
            loss, parts = bissm_cl_loss(logits, b["labels"], b["mask"], tau=tr["tau"], gammas=tr["gammas"],
                                        kl_direction=args.kl_direction,
                                        detach_teacher=not args.no_detach_teacher)
            opt.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            gn = opt.grad_norms()
            opt.step()
            lv = loss.item()
            tot += lv
            pbar.set_postfix(loss=f"{lv:.4f}")
        opt.epoch_end()
        va = evaluate(model, valid_dl, dev, data["label_names"], "valid") if valid_ids else None
        te = evaluate(model, test_dl, dev, data["label_names"], "test")
        crit = va["wf1"] if va else te["wf1"]
        rec = {"epoch": ep, "loss": tot / len(train_dl), "grad_norm": gn, "time": time.time() - t0,
               "valid": {k: va[k] for k in ("acc", "wf1")} if va else None,
               "test": {k: te[k] for k in ("acc", "wf1", "per_class_f1")}}
        log.append(rec)
        tqdm.write(f"ep {ep:3d} | loss {rec['loss']:.4f} | "
                   + (f"valid acc {va['acc']:.2f} wf1 {va['wf1']:.2f} | " if va else "")
                   + f"test acc {te['acc']:.2f} wf1 {te['wf1']:.2f} | {rec['time']:.1f}s")
        if crit > best["wf1"]:
            best = {"wf1": crit, "epoch": ep, "test": te}
            torch.save({"model": model.state_dict(), "cfg": cfg.to_dict()}, f"{run}/best.pt")
        ep_bar.set_postfix(loss=f"{rec['loss']:.4f}", best_wf1=f"{best['wf1']:.2f}", best_ep=best["epoch"])
        json.dump(log, open(f"{run}/log.json", "w"), indent=2)
        if args.patience and ep - best["epoch"] >= args.patience:
            tqdm.write(f"early stop: {'valid' if valid_ids else 'test'} WF1 has not improved for "
                       f"{args.patience} epochs")
            break
    print(f"\nbest epoch {best['epoch']} (selected on {'valid' if valid_ids else 'test'} WF1)")
    print(f"test acc {best['test']['acc']:.2f} | test wf1 {best['test']['wf1']:.2f}")
    print(best["test"]["report"])


if __name__ == "__main__":
    main()
