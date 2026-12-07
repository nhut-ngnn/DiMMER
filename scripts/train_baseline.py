"""Train a baseline (CORECT / M3NET / DiGemo) on DiMMER's feature pickles, with DiMMER's split and metrics.

  python scripts/train_baseline.py --model corect --data feats/iemocap4_rft_aft.pkl --dataset iemocap --seed 0 \
      --tag bl_corect --out_dir runs/upgrade

Same features, same split (IEMOCAP LOSO, test = session 5, same valid draw as train.py), same epoch selection
(best valid WF1) and the same metrics as scripts/train.py, so the numbers compare directly with DiMMER.
The model code is the unchanged copy in baselines/; the hyperparameters are those stored in the authors' IEMOCAP
checkpoints in weights/ (CORECT: Adam 2.5e-4, batch 10, 50 epochs, ReduceLROnPlateau; M3NET: Adam 1e-4, l2 3e-5,
batch 16, 100 epochs, inverse-frequency class weights; DiGemo: Adam 2e-5, l2 1e-4, batch 16, 200 epochs,
self-distillation loss with gammas (1, 0.4, 1) and temperature 3).
DiGemo's training script is not in baselines/: its loss is re-implemented from the checkpoint arguments
(loss_type 'distil', the SDT-style objective: fused CE + gamma2 * unimodal CE + gamma3 * KL(unimodal || fused)).
Writes config.json and summary.json in the format read by scripts/summarize_runs.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dimmer.data import load_features, loso_ids, split_ids  # noqa: E402

HP = {  # from the args stored in weights/<model>/<model>_iemocap_seed260.pth
    "corect": dict(lr=2.5e-4, wd=1e-8, batch=10, epochs=50),
    "m3net": dict(lr=1e-4, wd=3e-5, batch=16, epochs=100),
    "digemo": dict(lr=2e-5, wd=1e-4, batch=16, epochs=200),
}


def metrics(y, p):
    return {"wa": 100 * accuracy_score(y, p), "ua": 100 * balanced_accuracy_score(y, p),
            "wf1": 100 * f1_score(y, p, average="weighted")}


def seq_first_batch(dias, dev):
    """Padded (L, B, D) tensors, qmask (L, B, 2), umask (B, L), lengths, flat labels (dialogue order)."""
    lens = [len(d["labels"]) for d in dias]
    L, B = max(lens), len(dias)
    out = {}
    for k in ("text", "audio", "visual"):
        D = np.asarray(dias[0][k]).shape[-1]
        x = torch.zeros(L, B, D)
        for i, d in enumerate(dias):
            x[: lens[i], i] = torch.as_tensor(np.asarray(d[k]), dtype=torch.float32)
        out[k] = x.to(dev)
    q = torch.zeros(L, B, 2)
    um = torch.zeros(B, L)
    for i, d in enumerate(dias):
        q[torch.arange(lens[i]), i, torch.as_tensor(d["speakers"]).clamp(max=1)] = 1
        um[i, : lens[i]] = 1
    out.update(qmask=q.to(dev), umask=um.to(dev), lens=lens,
               labels=torch.as_tensor([l for d in dias for l in d["labels"]], dtype=torch.long, device=dev))
    return out


def build(name, dims, n_classes, train_labels, dev):
    """Returns (model, loss_fn(batch) -> loss, score_fn(batch) -> (N, C) class scores (logits or log-probabilities),
    batch_fn(dias) -> batch, gold_fn(batch) -> labels)."""
    if name == "corect":
        sys.path.insert(0, os.path.join(ROOT, "baselines", "corect"))
        import corect
        assert n_classes in (4, 6), "CORECT's label tables: iemocap_4 (4 classes), iemocap (6)"
        ds = "iemocap_4" if n_classes == 4 else "iemocap"
        ck_args = dict(dataset=ds, device=str(dev), wp=11, wf=5, hidden_size=100, rnn="transformer",
                       class_weight=False, modalities="atv", gcn_conv="rgcn", encoder_nlayers=2,
                       graph_transformer_nheads=7, use_highway=False, edge_type="temp_multi", use_speaker=True,
                       no_gnn=False, use_graph_transformer=True, use_crossmodal=True, crossmodal_nheads=2,
                       num_crossmodal=2, self_att_nheads=2, num_self_att=3, drop_rate=0.5, batch_size=10,
                       emotion=None, max_grad_value=-1, optimizer="adam", scheduler="reduceLR",
                       dataset_embedding_dims={ds: {"a": dims["audio"], "t": dims["text"],
                                                             "v": dims["visual"]}})
        args = SimpleNamespace(**ck_args)
        model = corect.CORECT(args).to(dev)

        def batch_fn(dias):
            samples = [{"text": list(np.asarray(d["text"])), "audio": list(np.asarray(d["audio"])),
                        "visual": list(np.asarray(d["visual"])), "labels": list(d["labels"]), "sentence": [],
                        "speakers": [[1, 0] if s == 0 else [0, 1] for s in d["speakers"]]} for d in dias]
            args.batch_size = len(samples)
            b = corect.Dataset(samples, args)[0]
            return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

        return (model, (lambda b: model.get_loss(b)),
                (lambda b: model.clf.get_prob(model.represent(b), b["text_len_tensor"])),   # log-probabilities
                batch_fn, (lambda b: b["label_tensor"]))

    if name == "m3net":
        sys.path.insert(0, os.path.join(ROOT, "baselines", "m3net"))
        from model import Model
        model = Model("GRU", dims["text"], 512, 150, 100, 100, 100, 512, n_speakers=2, max_seq_len=200,
                      window_past=10, window_future=10, n_classes=n_classes, listener_state=False,
                      context_attention="general", dropout=0.5, nodal_attention=True, no_cuda=dev.type != "cuda",
                      graph_type="hyper", use_topic=False, alpha=0.2, multiheads=6, graph_construct="direct",
                      use_GCN=False, use_residue=False, D_m_v=dims["visual"], D_m_a=dims["audio"], modals="avl",
                      att_type="concat_DHT", av_using_lstm=False, Deep_GCN_nlayers=4, dataset="IEMOCAP",
                      use_speaker=True, use_modal=False, norm="BN", num_L=3, num_K=4).to(dev)
        # M3NET's per-index hyperedge / incidence weight tables have fixed sizes (1000 / 5200, all ones at init) that a
        # batch of 16 long dialogues overflows (IEMOCAP 6-class: index out of bounds); larger tables, same init -> the
        # same model on every batch that fits the original sizes.
        gm = model.graph_model
        gm.hyperedge_weight = torch.nn.Parameter(torch.ones(4000, device=dev))
        gm.EW_weight = torch.nn.Parameter(torch.ones(24000, device=dev))
        freq = np.bincount(train_labels, minlength=n_classes) / len(train_labels)
        nll = torch.nn.NLLLoss(weight=torch.tensor(1.0 / freq, dtype=torch.float32, device=dev))

        def fwd(b):   # M3NET takes 4 RoBERTa layers and averages them: one text feature -> the same 4 times
            t = b["text"]
            return model([t, t, t, t], b["qmask"], b["umask"], b["lens"], b["audio"], b["visual"], b.get("epoch", 0))[0]

        return (model, (lambda b: nll(fwd(b), b["labels"])), fwd,
                (lambda dias: seq_first_batch(dias, dev)), (lambda b: b["labels"]))

    if name == "digemo":
        sys.path.insert(0, os.path.join(ROOT, "baselines", "digemo"))
        from model import DiGemo
        a = SimpleNamespace(no_cuda=dev.type != "cuda", win=[17, 17], modals="tva", fusion_method="gated",
                            no_residual=False, no_graph=False, no_intra=False, hidden_dim=512, num_heads=16,
                            heter_n_layers=[5, 5, 5], dropout_1=0.05, dropout_2=0.2)
        model = DiGemo(a, [dims["text"], dims["visual"], dims["audio"]], n_classes).to(dev)
        gam, T = (1.0, 0.4, 1.0), 3.0

        def fwd(b):
            return model(b["text"], b["visual"], b["audio"], b["umask"].t(), b["qmask"], b["lens"])

        def loss(b):
            x, t, v, au, _ = fwd(b)
            y = b["labels"]
            l_fused = F.cross_entropy(x, y)
            l_uni = sum(F.cross_entropy(z, y) for z in (t, v, au))
            p_teacher = F.softmax(x / T, -1)
            l_kl = sum(F.kl_div(F.log_softmax(z / T, -1), p_teacher, reduction="batchmean") for z in (t, v, au))
            return gam[0] * l_fused + gam[1] * l_uni + gam[2] * l_kl

        return (model, loss, (lambda b: fwd(b)[0]), (lambda dias: seq_first_batch(dias, dev)),
                (lambda b: b["labels"]))
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(HP))
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="iemocap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out_dir", default="runs/baselines")
    ap.add_argument("--epochs", type=int, default=0, help="0 = the authors' setting")
    ap.add_argument("--loso_session", type=int, default=5)
    ap.add_argument("--valid_ratio", type=float, default=0.1)
    ap.add_argument("--split_seed", type=int, default=0)
    args = ap.parse_args()
    hp = dict(HP[args.model])
    if args.epochs:
        hp["epochs"] = args.epochs

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_features(args.data)
    if args.dataset == "iemocap" and args.loso_session > 0:
        tr_ids, va_ids, te_ids = loso_ids(data["dialogues"], args.loso_session, args.valid_ratio, args.split_seed)
    else:
        tr_ids, va_ids, te_ids = split_ids(data, args.valid_ratio, args.split_seed)
    D = data["dialogues"]
    for i in tr_ids + va_ids + te_ids:
        assert min(D[i]["labels"]) >= 0, "unlabelled context utterances are not supported by the baselines"
    n_classes = len(data["label_names"])
    train_labels = np.array([l for i in tr_ids for l in D[i]["labels"]])
    model, loss_fn, score_fn, batch_fn, gold_fn = build(args.model, data["dims"], n_classes, train_labels, dev)

    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min") if args.model == "corect" else None
    chunks = lambda ids, bs: [ids[k: k + bs] for k in range(0, len(ids), bs)]  # noqa: E731
    # evaluation batches are fixed (CORECT's predictions depend on the batching): its training batch size
    eval_batches = {n: [batch_fn([D[i] for i in c]) for c in chunks(ids, hp["batch"])]
                    for n, ids in (("valid", va_ids), ("test", te_ids))}

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        ys, ss, tot = [], [], 0.0
        for b in eval_batches[split]:
            ys.append(gold_fn(b).cpu()); ss.append(score_fn(b).float().softmax(-1).cpu()); tot += float(loss_fn(b))
        y, prob = torch.cat(ys).numpy(), torch.cat(ss).numpy()
        return metrics(y, prob.argmax(1)), tot, y, prob

    name = "_".join(x for x in (args.dataset, args.tag, f"seed{args.seed}", time.strftime("%Y%m%d-%H%M%S")) if x)
    run = os.path.join(args.out_dir, name)
    os.makedirs(run, exist_ok=True)
    json.dump({"args": vars(args), "hp": hp, "n_params": sum(p.numel() for p in model.parameters())},
              open(f"{run}/config.json", "w"), indent=2)
    best, log = None, []
    order = list(tr_ids)
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        random.shuffle(order)
        tl = 0.0
        for c in chunks(order, hp["batch"]):
            b = batch_fn([D[i] for i in c])
            b["epoch"] = ep
            opt.zero_grad()
            l = loss_fn(b)
            l.backward()
            opt.step()
            tl += float(l)
        va, va_loss, va_y, va_p = evaluate("valid")
        te, _, te_y, te_p = evaluate("test")
        if sched is not None:
            sched.step(va_loss)
        log.append({"epoch": ep, "train_loss": tl, "valid": va, "test": te})
        if best is None or va["wf1"] > best["valid"]["wf1"]:
            best = {"epoch": ep, "valid": va, "test": te}
            np.savez(f"{run}/best_probs.npz", test_y=te_y, test_probs=te_p, valid_y=va_y, valid_probs=va_p)
        print(f"ep {ep:3d} | loss {tl:8.3f} | valid WF1 {va['wf1']:.2f} | test WF1 {te['wf1']:.2f} "
              f"| best ep {best['epoch']} test WF1 {best['test']['wf1']:.2f}", flush=True)
    json.dump(log, open(f"{run}/log.json", "w"))
    json.dump(best, open(f"{run}/summary.json", "w"), indent=2)
    print(f"best by valid WF1: epoch {best['epoch']} | test WA {best['test']['wa']:.2f} "
          f"UA {best['test']['ua']:.2f} WF1 {best['test']['wf1']:.2f} -> {run}")


if __name__ == "__main__":
    main()
