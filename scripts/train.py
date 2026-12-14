"""Train and evaluate DiMMER on pre-extracted utterance features.

  python scripts/train.py --data feats/iemocap_rft_wavlm.pkl --dataset iemocap --seed 0
  python scripts/train.py --data feats/meld_rft_wavlm.pkl    --dataset meld    --seed 0

IEMOCAP is evaluated leave-one-session-out: test on session 5, train on sessions 1-4 with --valid_ratio of their
dialogues held out for epoch selection (--loso_session N for another fold). MELD uses its official splits.
Each run writes config.json, log.json (per-epoch metrics and confusion matrices), best.pt, best_probs.npz and
summary.json to <out_dir>/<dataset>_<tag>_seed<seed>_<time>/.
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
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dimmer import PRESETS, DiMMER, DiMMERConfig, MultiOptimizer, dimmer_loss  # noqa: E402
from dimmer.data import DialogueDataset, collate, load_features, loso_ids, split_ids  # noqa: E402


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def to_dev(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, dev, label_names, desc="eval"):
    model.eval()
    ys, probs, nll = [], {h: [] for h in ("x",) + model.mods}, 0.0
    for b in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        b = to_dev(b, dev)
        logits = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"])
        valid = b["mask"] & (b["labels"] >= 0)
        ys.append(b["labels"][valid].cpu())
        nll += F.cross_entropy(logits["x"][valid], b["labels"][valid], reduction="sum").item()
        for h in probs:
            probs[h].append(logits[h].softmax(-1)[valid].cpu())
    y, prob = torch.cat(ys).numpy(), torch.cat(probs["x"]).numpy()
    p = prob.argmax(-1)
    # WA = accuracy over utterances, UA = mean per-class recall, WF1 = support-weighted F1
    res = {"wa": 100 * accuracy_score(y, p), "ua": 100 * balanced_accuracy_score(y, p),
           "wf1": 100 * f1_score(y, p, average="weighted"),
           "loss": nll / len(y), "y": y, "probs": prob, "head_probs": {h: torch.cat(v).numpy() for h, v in probs.items() if h != "x"}}
    per = f1_score(y, p, average=None, labels=list(range(len(label_names))), zero_division=0)
    res["per_class_f1"] = {n: round(100 * float(v), 2) for n, v in zip(label_names, per)}
    res["cm"] = confusion_matrix(y, p, labels=list(range(len(label_names)))).tolist()   # rows: true, cols: pred
    res["report"] = classification_report(y, p, labels=list(range(len(label_names))),
                                          target_names=label_names, digits=4, zero_division=0)
    return res


def format_cm(cm, names, title):
    """Confusion matrix as text: rows = true label, columns = predicted label, last column = recall (%)."""
    w = max(5, max(len(n) for n in names) + 1)
    lines = [f"{title} (rows true, cols pred)", " " * w + "".join(f"{n[:w - 1]:>{w}s}" for n in names) + "   rec"]
    for n, row in zip(names, cm):
        lines.append(f"{n:>{w}s}" + "".join(f"{v:{w}d}" for v in row) + f"{100 * row[names.index(n)] / max(1, sum(row)):6.1f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Train / evaluate DiMMER on pre-extracted utterance features.")
    ap.add_argument("--data", required=True, help="feature pickle (scripts/extract_features.py, probe_layers.py)")
    ap.add_argument("--dataset", default="iemocap", choices=list(PRESETS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, help="dialogues per batch (default: preset, 8)")
    ap.add_argument("--lr", type=float, help="default: preset (IEMOCAP 1e-4, MELD 5e-6)")
    ap.add_argument("--tau", type=float, help="KL temperature (default: preset, IEMOCAP 1, MELD 10)")
    ap.add_argument("--lambdas", type=str,
                    help="lambda1,lambda2: weights of the unimodal CE and of the collaborative KL terms "
                         "(the fused CE has weight 1; default 0.25,0.5)")
    ap.add_argument("--dropout", type=float, help="default: preset (IEMOCAP 0.5, MELD 0.4)")
    ap.add_argument("--input_dropout", type=float, default=0.3, help="dropout on the input features")
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--d_state", type=int, default=64, help="SSM state size")
    ap.add_argument("--n_layers", type=int, default=1, help="context-encoder layers per modality")
    # ablations
    ap.add_argument("--context_encoder", default="cbmb", choices=["cbmb", "transformer", "gru"],
                    help="ablation: replace the CBMB by a Transformer layer (no causal mask) or a BiGRU")
    ap.add_argument("--modalities", default="t,a,v", help="modality branches that are built, e.g. 't', 'a,v'")
    ap.add_argument("--no_ssm", action="store_true", help="drop the bidirectional SSM sub-block of the CBMB")
    ap.add_argument("--unidirectional", action="store_true", help="forward (causal) SSM scan only")
    ap.add_argument("--no_ffn", action="store_true", help="drop the ConvFFN sub-block of the CBMB")
    ap.add_argument("--no_rcaf", action="store_true", help="no RCAF fusion (O_m = H_m, O_x = sum of H_m)")
    ap.add_argument("--no_pe", action="store_true", help="no positional encoding")
    ap.add_argument("--no_speaker", action="store_true", help="no speaker embedding")
    ap.add_argument("--detach_teacher", action="store_true", help="stop gradients through the KL targets")
    # evaluation protocol
    ap.add_argument("--loso_session", type=int, default=5,
                    help="IEMOCAP: test on this session, train/valid on the others; 0 = use the "
                         "train/valid/test split stored in the features")
    ap.add_argument("--valid_ratio", type=float, default=0.1,
                    help="fraction of the train dialogues held out as valid (when the features have no valid split)")
    ap.add_argument("--select", default="wf1_loss", choices=["wf1_loss", "wf1"],
                    help="best epoch: wf1_loss = lowest valid loss (CE of the fused head) among the epochs whose "
                         "valid WF1 is within --wf1_tol of the best valid WF1 so far; wf1 = highest valid WF1")
    ap.add_argument("--wf1_tol", type=float, default=0.5, help="WF1 points treated as a tie")
    ap.add_argument("--seed", type=int, default=0, help="model init / data order")
    ap.add_argument("--split_seed", type=int, default=0, help="draw of the valid dialogues")
    # runtime
    ap.add_argument("--ssm_backend", default="auto", choices=["auto", "torch", "cuda"])
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less GPU memory)")
    ap.add_argument("--no_cudnn", action="store_true", help="needed on old GPUs (e.g. K80)")
    ap.add_argument("--tag", default="", help="added to the run directory name")
    ap.add_argument("--out_dir", default="runs")
    args = ap.parse_args()

    preset = PRESETS[args.dataset]
    tr = dict(preset["train"])
    for k in ("batch_size", "lr", "tau"):
        if getattr(args, k) is not None:
            tr[k] = getattr(args, k)
    if args.lambdas:
        tr["lambdas"] = tuple(float(x) for x in args.lambdas.split(","))
    assert len(tr["lambdas"]) == 2 and min(tr["lambdas"]) >= 0, tr["lambdas"]

    seed_all(args.seed)
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_features(args.data)
    loso = args.dataset == "iemocap" and args.loso_session > 0
    if loso:
        train_ids, valid_ids, test_ids = loso_ids(data["dialogues"], args.loso_session, args.valid_ratio,
                                                  args.split_seed)
    else:
        train_ids, valid_ids, test_ids = split_ids(data, args.valid_ratio, args.split_seed)

    mcfg = dict(preset["model"])
    mcfg.update(d_text=data["dims"]["text"], d_audio=data["dims"]["audio"], d_visual=data["dims"]["visual"],
                d_model=args.d_model, d_ffn=args.d_model, d_state=args.d_state, n_layers=args.n_layers,
                context_encoder=args.context_encoder, ssm_backend=args.ssm_backend, grad_ckpt=args.grad_ckpt,
                modalities=tuple(m.strip() for m in args.modalities.split(",")),
                use_ssm=not args.no_ssm, bidirectional=not args.unidirectional, use_ffn=not args.no_ffn,
                use_rcaf=not args.no_rcaf, use_pe=not args.no_pe, use_speaker=not args.no_speaker,
                input_dropout=args.input_dropout, n_classes=len(data["label_names"]))
    n_spk = 1 + int(max(max(d["speakers"]) for d in data["dialogues"].values()))
    mcfg["n_speakers"] = max(n_spk, mcfg.get("n_speakers", 1))
    mcfg["max_len"] = max(512, int(max(len(d["labels"]) for d in data["dialogues"].values())))
    if args.dropout is not None:
        mcfg["dropout"] = args.dropout
    cfg = DiMMERConfig(**mcfg)

    model = DiMMER(cfg).to(dev)
    opt = MultiOptimizer(model, lr=tr["lr"])
    mk = lambda ids, sh: DataLoader(DialogueDataset(data, ids), batch_size=tr["batch_size"],  # noqa: E731
                                    shuffle=sh, collate_fn=collate)
    train_dl, valid_dl, test_dl = mk(train_ids, True), mk(valid_ids, False), mk(test_ids, False)

    name = "_".join(x for x in (args.dataset, args.tag, f"seed{args.seed}", time.strftime("%Y%m%d-%H%M%S")) if x)
    run = os.path.join(args.out_dir, name)
    os.makedirs(run, exist_ok=True)
    json.dump({"model": cfg.to_dict(), "train": tr, "args": vars(args)}, open(f"{run}/config.json", "w"), indent=2)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | "
          f"dialogues train/valid/test = {len(train_ids)}/{len(valid_ids)}/{len(test_ids)}"
          + (f" (LOSO, test = session {args.loso_session})" if loso else "") + f" | device {dev}")
    print(f"modalities: {'+'.join(model.mods)} | context encoder: {cfg.context_encoder}")
    print(f"loss weights: fused CE 1, lambda1 (unimodal CE) {tr['lambdas'][0]}, lambda2 (KL) {tr['lambdas'][1]} | "
          f"tau {tr['tau']} | lr {tr['lr']} | batch {tr['batch_size']}")

    best, log, cand = {"epoch": None}, [], {}   # cand: epoch -> (wf1, loss, state, valid, test)
    tol = args.wf1_tol if args.select == "wf1_loss" else 0.0
    ep_bar = tqdm(range(1, args.epochs + 1), desc="epochs", unit="ep", dynamic_ncols=True)
    for ep in ep_bar:
        model.train()
        t0, tot, gn = time.time(), 0.0, None
        pbar = tqdm(train_dl, desc=f"train ep {ep}", leave=False, dynamic_ncols=True)
        for b in pbar:
            b = to_dev(b, dev)
            logits = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"])
            loss, _ = dimmer_loss(logits, b["labels"], b["mask"], tau=tr["tau"], lambdas=tr["lambdas"],
                                  detach_teacher=args.detach_teacher)
            opt.zero_grad()
            loss.backward()
            gn = opt.grad_norms()
            opt.step()
            lv = loss.item()
            tot += lv
            pbar.set_postfix(loss=f"{lv:.4f}")
        va = evaluate(model, valid_dl, dev, data["label_names"], "valid") if valid_ids else None
        te = evaluate(model, test_dl, dev, data["label_names"], "test")
        sel = va or te
        rec = {"epoch": ep, "loss": tot / len(train_dl), "grad_norm": gn, "time": time.time() - t0,
               "valid": {k: va[k] for k in ("wa", "ua", "wf1", "loss", "cm")} if va else None,
               "test": {k: te[k] for k in ("wa", "ua", "wf1", "loss", "per_class_f1", "cm")}}
        log.append(rec)
        tqdm.write(f"ep {ep:3d} | loss {rec['loss']:.4f} | "
                   + (f"valid WA {va['wa']:.2f} UA {va['ua']:.2f} WF1 {va['wf1']:.2f} loss {va['loss']:.4f} | "
                      if va else "")
                   + f"test WA {te['wa']:.2f} UA {te['ua']:.2f} WF1 {te['wf1']:.2f} | {rec['time']:.1f}s")
        for name, r in (("valid", va), ("test", te)):
            if r:
                tqdm.write(format_cm(r["cm"], data["label_names"], f"  ep {ep} {name}"))
        # keep every epoch that can still be selected (WF1 within tol of the best WF1 so far)
        cand[ep] = (sel["wf1"], sel["loss"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    va, te)
        top = max(c[0] for c in cand.values())
        cand = {e: c for e, c in cand.items() if c[0] >= top - tol}
        if args.select == "wf1_loss":
            pick = min(cand, key=lambda e: (cand[e][1], e))
        else:
            pick = min(cand, key=lambda e: (-cand[e][0], e))       # earliest epoch with the highest WF1
        if pick != best["epoch"]:
            wf1, vloss, state, va, te = cand[pick]
            best = {"wf1": wf1, "loss": vloss, "epoch": pick, "test": te}
            torch.save({"model": state, "cfg": cfg.to_dict()}, f"{run}/best.pt")
            heads = {f"{s}_probs_{h}": r["head_probs"][h] for s, r in (("test", te), ("valid", va)) if r
                     for h in model.mods}
            np.savez(f"{run}/best_probs.npz", label_names=np.array(data["label_names"]),
                     test_y=te["y"], test_probs=te["probs"],
                     **({"valid_y": va["y"], "valid_probs": va["probs"]} if va else {}), **heads)
        ep_bar.set_postfix(loss=f"{rec['loss']:.4f}", best_wf1=f"{best['wf1']:.2f}", best_ep=best["epoch"])
        json.dump(log, open(f"{run}/log.json", "w"), indent=2)
    json.dump({"best_epoch": best["epoch"], "select": args.select, "select_wf1": best["wf1"],
               "select_loss": best["loss"],
               "test": {k: best["test"][k] for k in ("wa", "ua", "wf1", "per_class_f1", "cm")}},
              open(f"{run}/summary.json", "w"), indent=2)
    rule = (f"lowest loss among WF1 within {tol} of the best" if args.select == "wf1_loss" else "highest WF1")
    print(f"\nbest epoch {best['epoch']} (selected on {'valid' if valid_ids else 'test'}: {rule}; "
          f"WF1 {best['wf1']:.2f}, loss {best['loss']:.4f})")
    print(f"test WA {best['test']['wa']:.2f} | UA {best['test']['ua']:.2f} | WF1 {best['test']['wf1']:.2f}")
    print(best["test"]["report"])
    print(format_cm(best["test"]["cm"], data["label_names"], f"test, epoch {best['epoch']}"))


if __name__ == "__main__":
    main()
