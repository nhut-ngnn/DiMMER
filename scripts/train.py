"""Train / evaluate DiMMER on pre-extracted features.

  python scripts/train.py --data feats/iemocap_rft_wavlm.pkl --dataset iemocap --epochs 50
  # defaults on IEMOCAP (3 seeds: valid WF1 72.26, test session 5 WA 70.59 / WF1 70.53 +- 0.71): d_model 256,
  # d_state 64, input dropout 0.3, lambdas 0.25,0.5, KL without detached teacher, on fine-tuned RoBERTa-large text +
  # WavLM-large (layers 12-19) audio + CLIP-B.
  # Paper: --d_model 1024 --d_state 512 --input_dropout 0 --lambdas 1,1 --detach_teacher
  # IEMOCAP is evaluated leave-one-session-out by default: test on session 5 only, train on sessions 1-4
  # with --valid_ratio of their dialogues held out for epoch selection
  # (--loso_session N for another fold, 0 = train/valid/test split of the features)
  python scripts/train.py --data feats/meld_bert_w2v_clip.pkl    --dataset meld    --epochs 50
"""
from __future__ import annotations

import argparse
import glob
import copy
import math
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
from dimmer.aux import aux_losses  # noqa: E402
from dimmer.regularizers import SAM, ogm_apply, ogm_coefficients, rdrop_kl, supcon  # noqa: E402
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
        if model.crf is not None:   # posterior marginals of the speaker-aware CRF replace the fused softmax
            logits = {**logits, "x": model.crf.marginals(logits["x"], b["speakers"], b["mask"],
                                                            logits.get("crf_h"))}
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="features pickle (required unless --resume)")
    ap.add_argument("--dataset", default="iemocap", choices=list(PRESETS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--tau", type=float)
    ap.add_argument("--lambdas", type=str,
                    help="lambda1,lambda2: weights of the unimodal CE and of the collaborative KL terms (the fused CE has weight 1; default 0.25,0.5; paper 1,1)")
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--d_model", type=int, default=256, help="paper: 1024")
    ap.add_argument("--d_state", type=int, default=64, help="paper: 512")
    ap.add_argument("--n_layers", type=int, default=1, help="LRBM layers per modality")
    ap.add_argument("--no_ssm", action="store_true", help="ablation: drop the Bi-SSM sub-block of the LRBM")
    ap.add_argument("--unidirectional", action="store_true", help="ablation: forward (causal) SSM scan only")
    ap.add_argument("--no_ffn", action="store_true", help="ablation: drop the ConvFFN sub-block of the LRBM")
    ap.add_argument("--no_mcaf", action="store_true", help="ablation: no MCAF fusion (O_m = H_m, O_x = sum H_m)")
    ap.add_argument("--no_pe", action="store_true", help="ablation: no positional encoding")
    ap.add_argument("--no_speaker", action="store_true", help="ablation: no speaker embedding")
    ap.add_argument("--modalities", default="t,a,v",
                    help="modalities whose branches are built (ablation), e.g. 't', 'a,v', 't,a,v'")
    ap.add_argument("--graph", default="none", choices=["none", "pre", "post"],
                    help="multimodal relational dialogue graph (dimmer/graph.py): before MCAF or as a parallel branch")
    ap.add_argument("--graph_wp", type=int, default=11)
    ap.add_argument("--graph_wf", type=int, default=5)
    ap.add_argument("--graph_speaker", action="store_true", help="split temporal relations by same/other speaker")
    ap.add_argument("--graph_dropout", type=float, default=None, help="dropout inside the graph (default: --dropout)")
    ap.add_argument("--graph_edge_drop", type=float, default=0.0, help="DropEdge probability in the graph")
    ap.add_argument("--crf", type=float, default=0.0,
                    help="> 0: weight of the speaker-aware CRF loss (dimmer/crf.py); prediction = CRF marginals")
    ap.add_argument("--text_views", type=int, default=1,
                    help="> 1: the text features are this many concatenated encoders, mixed by a gate (dimmer/views.py)")
    ap.add_argument("--view_drop", type=float, default=0.0, help="training: drop each text view with this prob.")
    ap.add_argument("--aux_aff", type=float, default=0.0,
                    help="> 0: weight of the affect multi-task loss (IEMOCAP VAD CCC / MELD sentiment CE, dimmer/aux.py); "
                         "needs a pickle from scripts/add_aux_labels.py")
    ap.add_argument("--aux_shift", type=float, default=0.0, help="> 0: weight of the emotion-shift BCE (dimmer/aux.py)")
    ap.add_argument("--oof_fold", default=None,
                    help="k/K: train without fold k of K of the training dialogues and save the best model's "
                         "predictions on it (oof.npz): cross-fitted teacher for --distill")
    ap.add_argument("--distill", default=None,
                    help="glob of teacher run dirs with oof.npz: soft targets = mean of their out-of-fold predictions")
    ap.add_argument("--distill_beta", type=float, default=1.0)
    ap.add_argument("--distill_tau", type=float, default=2.0)
    ap.add_argument("--crop", type=float, default=0.0,
                    help="probability of training on a random contiguous sub-dialogue (augmentation)")
    ap.add_argument("--crop_min", type=float, default=0.5, help="minimum sub-dialogue length (fraction)")
    ap.add_argument("--lr_av", type=float, default=None,
                    help="own learning rate of the audio and visual branches (their heads collapse to the majority "
                         "class at the paper lr on MELD)")
    ap.add_argument("--task_loss", default="ce", choices=["ce", "gce", "sce"],
                    help="classification loss of every head: CE, generalized CE (noise robust) or symmetric CE")
    ap.add_argument("--gce_q", type=float, default=0.7)
    ap.add_argument("--sce_ab", type=float, nargs=2, default=[1.0, 1.0])
    ap.add_argument("--soft_f1", type=float, default=0.0, help="weight of the soft weighted-F1 loss on the fused head")
    ap.add_argument("--crf_dyn", action="store_true",
                    help="content-dependent CRF transitions A_t = A^r + W[h_t*h_(t-1); |h_t-h_(t-1)|]")
    ap.add_argument("--crf_lr", type=float, default=1e-2, help="lr of the CRF transition matrices")
    ap.add_argument("--fusion", default="sum", choices=["sum", "gated", "gated_moe"],
                    help="O_x from the O_m: sum = Eq. (15); gated = per-utterance modality gate; "
                         "gated_moe = gated + gate over the logits of the fused and unimodal heads")
    ap.add_argument("--modality_dropout", type=float, default=0.0,
                    help="training: per dialogue, probability of zeroing the input of one random modality")
    ap.add_argument("--input_dropout", type=float, default=0.3, help="dropout on the input features")
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--class_weights", default="none", choices=["none", "inv", "sqrt_inv"],
                    help="cross-entropy class weights from the train label frequencies (normalised to mean 1)")
    ap.add_argument("--tau_sq", action="store_true", help="multiply the KL terms by tau^2 (Hinton scaling)")
    ap.add_argument("--optimizer", default="adam", choices=["adam", "adamw"])
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--optim_mode", default="independent", choices=["independent", "hybrid", "shared"])
    ap.add_argument("--kl_direction", default="paper", choices=["paper", "kd"])
    ap.add_argument("--detach_teacher", action="store_true",
                    help="stop gradients through the teacher distributions of the KL terms (the default "
                         "before 2026-11-14); default: gradients flow both ways")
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
    # ---- upgrade options (linh_dev); the defaults reproduce the paper setting ----
    ap.add_argument("--sched", default="constant", choices=["constant", "cosine"],
                    help="lr schedule of every branch optimizer (paper: constant)")
    ap.add_argument("--warmup_epochs", type=float, default=0.0, help="linear warm-up (cosine schedule)")
    ap.add_argument("--min_lr_ratio", type=float, default=0.05, help="cosine floor, as a fraction of lr")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="> 0: evaluate / save an exponential moving average of the weights (e.g. 0.99); "
                         "lowers the seed variance of a 5M model trained on ~100 dialogues")
    ap.add_argument("--logit_adjust", type=float, default=0.0,
                    help="> 0: logit-adjusted CE with tau = this value and the train label prior")
    ap.add_argument("--ogm", type=float, default=0.0,
                    help="> 0: OGM-GE gradient modulation of the modality branches with this alpha (e.g. 0.5)")
    ap.add_argument("--ogm_no_noise", action="store_true", help="OGM without the GE noise term")
    ap.add_argument("--rdrop", type=float, default=0.0, help="> 0: R-Drop weight (two dropout passes, symmetric KL)")
    ap.add_argument("--supcon", type=float, default=0.0, help="> 0: weight of a supervised contrastive loss on O_x")
    ap.add_argument("--supcon_tau", type=float, default=0.1)
    ap.add_argument("--sam", type=float, default=0.0, help="> 0: sharpness-aware minimisation with this rho")
    ap.add_argument("--resume", default=None,
                    help="run directory with last.pt: continue training from its last finished epoch up to "
                         "--epochs (give a larger --epochs to train longer); the model / data arguments are "
                         "taken from its config.json")
    ap.add_argument("--stop_after", type=int, default=0,
                    help="> 0: stop after this epoch (schedule still laid out for --epochs); continue with --resume")
    ap.add_argument("--no_last_ckpt", action="store_true", help="do not write last.pt after every epoch")
    ap.add_argument("--kl_mode", default="mutual", choices=["mutual", "fused_teacher"],
                    help="mutual = Eq. (18); fused_teacher = unimodal heads distil from the detached fused head")
    ap.add_argument("--select", default="wf1_loss", choices=["wf1_loss", "wf1"],
                    help="best epoch: wf1_loss = lowest valid loss (CE of the fused head) among the epochs whose "
                         "valid WF1 is within --wf1_tol of the best valid WF1 so far; wf1 = highest valid WF1")
    ap.add_argument("--wf1_tol", type=float, default=0.5,
                    help="WF1 points treated as a tie (12 valid dialogues: smaller gaps are mostly noise)")
    ap.add_argument("--seed", type=int, default=0, help="model init / data order")
    ap.add_argument("--split_seed", type=int, default=0, help="draw of the valid dialogues")
    ap.add_argument("--no_cudnn", action="store_true", help="needed on old GPUs (e.g. K80)")
    ap.add_argument("--tag", default="", help="added to the run directory name")
    ap.add_argument("--out_dir", default="runs")
    args = ap.parse_args()
    if args.resume:
        # resume with the arguments of the original run; only --epochs / --resume (and logging) may change
        old = json.load(open(os.path.join(args.resume, "config.json")))["args"]
        keep = {"resume": args.resume, "epochs": args.epochs, "no_last_ckpt": args.no_last_ckpt,
                "stop_after": args.stop_after}
        for k, v in old.items():
            setattr(args, k, v)
        for k, v in keep.items():
            setattr(args, k, v)
    if not args.data:
        ap.error("--data is required (or --resume a run)")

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
    first = next(iter(data["dialogues"].values()))
    has_vad, has_sent = "vad" in first, "sent" in first
    assert args.aux_aff == 0 or has_vad or has_sent, "--aux_aff needs a pickle from scripts/add_aux_labels.py"
    loso = args.dataset == "iemocap" and args.loso_session > 0
    if loso:
        train_ids, valid_ids, test_ids = loso_ids(data["dialogues"], args.loso_session, args.valid_ratio,
                                                  args.split_seed)
    else:
        train_ids, valid_ids, test_ids = split_ids(data, args.valid_ratio, args.split_seed)

    held_ids = []
    if args.oof_fold:
        k, K = (int(v) for v in args.oof_fold.split("/"))
        order = sorted(train_ids)
        random.Random(12345).shuffle(order)          # the same folds for every seed
        held_ids = [d for j, d in enumerate(order) if j % K == k - 1]
        train_ids = [d for d in train_ids if d not in set(held_ids)]
        print(f"oof fold {k}/{K}: {len(train_ids)} train dialogues, {len(held_ids)} held out")
    if args.distill:
        acc = {}
        runs_t = sorted(glob.glob(os.path.join(args.distill, "oof.npz")))
        assert runs_t, args.distill
        for f in runs_t:
            z = np.load(f, allow_pickle=True)
            for did, pr in zip(z["dids"], z["probs"]):
                acc.setdefault(str(did), []).append(np.asarray(pr, dtype=np.float32))
        missing = [d for d in train_ids if d not in acc]
        assert not missing, f"{len(missing)} train dialogues without a teacher prediction"
        for d, ps in acc.items():
            if d in data["dialogues"]:
                data["dialogues"][d]["soft"] = np.mean(ps, 0)
        print(f"distillation: {len(runs_t)} teacher runs, {np.mean([len(acc[d]) for d in train_ids]):.1f} "
              f"predictions per train dialogue, beta {args.distill_beta}, tau {args.distill_tau}")

    mcfg = dict(preset["model"])
    mcfg.update(d_text=data["dims"]["text"], d_audio=data["dims"]["audio"],
                d_visual=data["dims"]["visual"], d_model=args.d_model, d_ffn=args.d_model,
                d_state=args.d_state, ssm_backend=args.ssm_backend, grad_ckpt=args.grad_ckpt,
                n_lrbm_layers=args.n_layers, modality_dropout=args.modality_dropout, fusion=args.fusion,
                graph=args.graph, graph_wp=args.graph_wp, graph_wf=args.graph_wf, graph_speaker=args.graph_speaker,
                graph_dropout=args.graph_dropout, graph_edge_drop=args.graph_edge_drop, crf=args.crf > 0, crf_dyn=args.crf_dyn, text_views=args.text_views, view_drop=args.view_drop,
                aux_vad=args.aux_aff > 0 and has_vad, aux_sent=args.aux_aff > 0 and has_sent, aux_shift=args.aux_shift > 0,
                modalities=tuple(m.strip() for m in args.modalities.split(",")),
                use_ssm=not args.no_ssm, bidirectional=not args.unidirectional, use_ffn=not args.no_ffn,
                use_mcaf=not args.no_mcaf, use_pe=not args.no_pe, use_speaker=not args.no_speaker,
                input_dropout=args.input_dropout,
                n_classes=len(data["label_names"]))
    n_spk = 1 + int(max(max(d["speakers"]) for d in data["dialogues"].values()))
    mcfg["n_speakers"] = max(n_spk, mcfg.get("n_speakers", 1))
    max_len = int(max(len(d["labels"]) for d in data["dialogues"].values()))
    mcfg["max_len"] = max(512, max_len)
    if args.dropout is not None:
        mcfg["dropout"] = args.dropout
    if args.paper_arch:
        mcfg.update(input_norm=False, spk_init_std=1.0, mcaf_residual=False)
    cfg = DiMMERConfig(**mcfg)

    model = DiMMER(cfg).to(dev)
    class_w = None
    if args.class_weights != "none":
        cnt = np.bincount([l for i in train_ids for l in data["dialogues"][i]["labels"] if l >= 0],
                          minlength=cfg.n_classes).astype(np.float64)
        w = 1.0 / np.maximum(cnt, 1)
        w = np.sqrt(w) if args.class_weights == "sqrt_inv" else w
        class_w = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
    logit_adj = None
    if args.logit_adjust > 0:
        cnt = np.bincount([l for i in train_ids for l in data["dialogues"][i]["labels"] if l >= 0],
                          minlength=cfg.n_classes).astype(np.float64)
        prior = np.maximum(cnt, 1) / cnt.sum()
        logit_adj = torch.tensor(args.logit_adjust * np.log(prior), dtype=torch.float32, device=dev)
    opt = MultiOptimizer(model, lr=tr["lr"], lrs={"crf": args.crf_lr, **({"a": args.lr_av, "v": args.lr_av} if getattr(args, "lr_av", None) else {})}, weight_decay=args.weight_decay, mode=args.optim_mode,
                         optimizer=args.optimizer)
    mk = lambda ids, sh: DataLoader(DialogueDataset(data, ids, args.crop if sh else 0.0, args.crop_min),  # noqa: E731
                                    batch_size=tr["batch_size"],  # noqa: E731
                                    shuffle=sh, collate_fn=collate)
    train_dl, valid_dl, test_dl = mk(train_ids, True), mk(valid_ids, False), mk(test_ids, False)
    scheds = []
    if args.sched == "cosine":
        total, warm = args.epochs * len(train_dl), int(args.warmup_epochs * len(train_dl))

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / max(1, warm)
            t = (step - warm) / max(1, total - warm)
            return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
        scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in opt.opts.values()]
    ema_model = None
    if args.ema > 0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
    eval_model = ema_model if ema_model is not None else model

    if args.resume:
        run = args.resume
    else:
        name = "_".join(x for x in (args.dataset, args.tag, f"seed{args.seed}", time.strftime("%Y%m%d-%H%M%S")) if x)
        run = os.path.join(args.out_dir, name)
        os.makedirs(run, exist_ok=True)
    json.dump({"model": cfg.to_dict(), "train": tr, "args": vars(args)}, open(f"{run}/config.json", "w"), indent=2)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | "
          f"dialogues train/valid/test = {len(train_ids)}/{len(valid_ids)}/{len(test_ids)}"
          + (f" (LOSO, test = session {args.loso_session})" if loso else "") + f" | device {dev}")
    print(f"modalities: {'+'.join(model.mods)}")
    print(f"loss weights: fused CE 1, lambda1 (unimodal CE) {tr['lambdas'][0]}, lambda2 (KL) {tr['lambdas'][1]} | tau {tr['tau']} | "
          f"lr {tr['lr']} | batch {tr['batch_size']}")

    best, log, cand = {"epoch": None}, [], {}   # cand: epoch -> (wf1, loss, state, valid, test)
    start_ep = 1
    if args.resume:
        try:
            ck = torch.load(os.path.join(run, "last.pt"), map_location="cpu", weights_only=False)
        except TypeError:   # torch < 1.13 has no weights_only
            ck = torch.load(os.path.join(run, "last.pt"), map_location="cpu")
        model.load_state_dict(ck["model"])
        if ema_model is not None:
            ema_model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        for sc, sd in zip(scheds, ck["scheds"]):
            sc.load_state_dict(sd)
        best, log, cand = ck["best"], ck["log"], ck["cand"]
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"])
        torch.set_rng_state(ck["rng"]["torch"])
        if torch.cuda.is_available() and ck["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        start_ep = ck["epoch"] + 1
        print(f"resumed {run} after epoch {ck['epoch']} (best epoch {best['epoch']}); training to epoch {args.epochs}")
        if scheds and ck.get("total_epochs") not in (None, args.epochs):
            print(f"note: the cosine schedule was laid out for {ck['total_epochs']} epochs and now spans "
                  f"{args.epochs}: the lr jumps to the new curve")
    tol = args.wf1_tol if args.select == "wf1_loss" else 0.0

    def one_pass(b):
        need_h = args.supcon > 0
        out = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"], return_features=need_h)
        logits, aux = out if need_h else (out, None)
        loss, _ = dimmer_loss(logits, b["labels"], b["mask"], tau=tr["tau"], lambdas=tr["lambdas"],
                              kl_direction=args.kl_direction, detach_teacher=args.detach_teacher,
                              label_smoothing=args.label_smoothing, class_weights=class_w,
                              tau_sq=args.tau_sq, logit_adjust=logit_adj, kl_mode=args.kl_mode,
                              task_loss=getattr(args, "task_loss", "ce"), gce_q=getattr(args, "gce_q", 0.7),
                              sce_ab=getattr(args, "sce_ab", (1.0, 1.0)), soft_f1=getattr(args, "soft_f1", 0.0))
        if need_h:
            loss = loss + args.supcon * supcon(aux["O"]["x"], b["labels"], b["mask"], args.supcon_tau)
        if args.aux_aff > 0 or args.aux_shift > 0:
            al = aux_losses(logits, b)
            loss = loss + args.aux_aff * al.get("aff", 0.0) + args.aux_shift * al.get("shift", 0.0)
        if args.distill and "soft" in b:
            loss = loss + args.distill_beta * distill_kl(logits["x"], b, args.distill_tau, logits.get("crf_h"))
        if args.crf > 0:
            loss = loss + args.crf * model.crf.nll(logits["x"], b["speakers"], b["labels"], b["mask"],
                                                     logits.get("crf_h"))
        return loss, logits

    def distill_kl(z, b, tau, logits_h=None):
        """tau^2 KL(q || p_s^tau): q = mean teacher probabilities sharpened / softened to temperature tau
        (q ~ p_bar^(1/tau)); p_s = the student's CRF marginals if it has a CRF, else its softmax."""
        ok = b["mask"].bool() & torch.isfinite(b["soft"]).all(-1)
        if not ok.any():
            return z.sum() * 0
        logp = (model.crf.marginals(z, b["speakers"], b["mask"], logits_h) if model.crf is not None
                else z.float().log_softmax(-1))[ok]
        logq_s = (logp / tau).log_softmax(-1)
        q = (b["soft"][ok].clamp_min(1e-8).log() / tau).softmax(-1)
        return tau ** 2 * (q * (q.clamp_min(1e-8).log() - logq_s)).sum(-1).mean()

    def step_loss(b):
        loss, logits = one_pass(b)
        if args.rdrop > 0:
            loss2, logits2 = one_pass(b)
            loss = 0.5 * (loss + loss2) + args.rdrop * rdrop_kl(logits["x"], logits2["x"], b["labels"], b["mask"])
        return loss, logits

    branch_groups = model.branch_parameters()
    sam = SAM(model.parameters(), args.sam) if args.sam > 0 else None
    ep_bar = tqdm(range(start_ep, args.epochs + 1), desc="epochs", unit="ep", dynamic_ncols=True)
    for ep in ep_bar:
        model.train()
        t0, tot, gn = time.time(), 0.0, None
        pbar = tqdm(train_dl, desc=f"train ep {ep}", leave=False, dynamic_ncols=True)
        for b in pbar:
            b = to_dev(b, dev)
            opt.zero_grad()
            loss, logits = step_loss(b)
            loss.backward()
            if sam is not None:     # gradient at w + e, applied to w
                sam.first_step()
                opt.zero_grad()
                step_loss(b)[0].backward()
                sam.second_step()
            if args.ogm > 0:
                ogm_apply(branch_groups, ogm_coefficients(logits, b["labels"], b["mask"], model.mods, args.ogm),
                          noise=not args.ogm_no_noise)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            gn = opt.grad_norms()
            opt.step()
            for sc in scheds:
                sc.step()
            if ema_model is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
                    for be, bm in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(bm)
            lv = loss.item()
            tot += lv
            pbar.set_postfix(loss=f"{lv:.4f}")
        va = evaluate(eval_model, valid_dl, dev, data["label_names"], "valid") if valid_ids else None
        te = evaluate(eval_model, test_dl, dev, data["label_names"], "test")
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
        cand[ep] = (sel["wf1"], sel["loss"], {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()},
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
        if not args.no_last_ckpt:   # everything needed to continue training from this epoch (--resume)
            ck = {"epoch": ep, "total_epochs": args.epochs, "model": model.state_dict(),
                  "ema": ema_model.state_dict() if ema_model is not None else None,
                  "opt": opt.state_dict(), "scheds": [sc.state_dict() for sc in scheds],
                  "best": best, "log": log, "cand": cand, "cfg": cfg.to_dict(),
                  "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                          "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
            torch.save(ck, f"{run}/last.pt.tmp")
            os.replace(f"{run}/last.pt.tmp", f"{run}/last.pt")   # atomic: a crash never leaves a broken file
        if args.stop_after and ep >= args.stop_after and ep < args.epochs:
            print(f"stopped after epoch {ep} (--stop_after); continue with: --resume {run} --epochs {args.epochs}")
            break
    if held_ids:   # out-of-fold predictions of the selected model (teacher for --distill)
        eval_model.load_state_dict(torch.load(f"{run}/best.pt", map_location=dev)["model"])
        hr = evaluate(eval_model, mk(held_ids, False), dev, data["label_names"], desc="oof")
        out, pos = [], 0
        for d in held_ids:
            lab = np.asarray(data["dialogues"][d]["labels"])
            pr = np.full((len(lab), hr["probs"].shape[1]), np.nan, dtype=np.float32)
            n = int((lab >= 0).sum())
            pr[lab >= 0] = hr["probs"][pos: pos + n]
            pos += n
            out.append(pr)
        assert pos == len(hr["probs"])
        probs = np.empty(len(out), dtype=object)
        probs[:] = out
        np.savez(f"{run}/oof.npz", dids=np.array(held_ids, dtype=object), probs=probs)
        print(f"oof fold WF1 {hr['wf1']:.2f} ({len(held_ids)} dialogues) -> {run}/oof.npz")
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
