"""Test-set representations of the MELD baselines (input of each model's final emotion classifier) -> .npz.

Each baseline runs from a clone of its official repository, trained on MELD with that repository's scripts
(one model per process: M3NET and DiGemo both ship a "model" module). Checkpoint paths are relative to --repo:
  corect  CORECT_EMNLP2023: runs/meld/meld_best_dev_f1_model_atv_seed<S>.pt, hook on clf.lin2 (batch size 10)
  m3net   M3NET:  runs/MELD_ckpt/checkpoints/best_model_MELD_<S>.pth, hook on smax_fc (hyper graph)
  digemo  DiGemo: runs/MELD_ep50/checkpoints/best_model_MELD_<S>.pth, hook on fusion_cls_layer
M3NET and DiGemo read the MELD features of DiGemo (--feats). Labels: 0 neutral, 1 surprise, 2 fear, 3 sadness,
4 joy, 5 disgust, 6 anger (all three repositories).

  python scripts/extract_meld_baselines.py --model corect --repo ../CORECT_EMNLP2023 --seed 260 \
      --out results/tsne/meld_corect.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

MODELS = ("corect", "m3net", "digemo")
FEATS = None   # MELD features of M3NET / DiGemo, set from --feats


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def run_corect(seed, dev):
    import pickle

    import corect
    ck = load(f"runs/meld/meld_best_dev_f1_model_atv_seed{seed}.pt")
    args = ck["args"]
    args.device = str(dev)
    model = corect.CORECT(args).to(dev)
    sd = ck["state_dict"]                                # the MELD checkpoints store the whole module
    model.load_state_dict(sd.state_dict() if isinstance(sd, torch.nn.Module) else sd)
    test = pickle.load(open("data/meld/data_meld.pkl", "rb"))["test"]
    ds = corect.Dataset(test, args)                      # its training batch size (10), as in its evaluation
    batches = [{k: (v.to(dev) if hasattr(v, "to") else v) for k, v in ds[i].items()} for i in range(len(ds))]
    return model, model.clf.lin2, batches, lambda m, b: (m(b), b["label_tensor"])


def run_m3net(seed, dev):
    from torch.utils.data import DataLoader

    from dataloader import DiGemoFeatureDataset
    from model import Model
    ck = load(f"runs/MELD_ckpt/checkpoints/best_model_MELD_{seed}.pth")
    a = argparse.Namespace(**ck["args"])
    a.no_cuda = dev.type != "cuda"
    # train.py sizes for MELD: D_m 1024 (concat_DHT), D_g 1024, D_p 150, D_e/D_h/D_a 100, graph_h 512, 9 speakers
    model = Model(a.base_model, 1024, 1024, 150, 100, 100, 100, 512, n_speakers=9, max_seq_len=200,
                  window_past=a.windowp, window_future=a.windowf, n_classes=7, listener_state=a.active_listener,
                  context_attention=a.attention, dropout=a.dropout, nodal_attention=a.nodal_attention,
                  no_cuda=a.no_cuda, graph_type=a.graph_type, use_topic=a.use_topic, alpha=a.alpha,
                  multiheads=a.multiheads, graph_construct=a.graph_construct, use_GCN=a.use_gcn,
                  use_residue=a.use_residue, D_m_v=342, D_m_a=300, modals=a.modals, att_type=a.mm_fusion_mthd,
                  av_using_lstm=a.av_using_lstm, Deep_GCN_nlayers=a.Deep_GCN_nlayers, dataset=a.Dataset,
                  use_speaker=a.use_speaker, use_modal=a.use_modal, norm=a.norm, num_L=a.num_L, num_K=a.num_K)
    model.load_state_dict(ck["model"])
    ds = DiGemoFeatureDataset(FEATS, "MELD", train=False)
    batches = list(DataLoader(ds, batch_size=a.batch_size, collate_fn=ds.collate_fn))

    def forward(m, data):   # as train_or_eval_graph_model (concat_DHT)
        t1, t2, t3, t4, v, au, qmask, umask, label = [d.to(dev) for d in data[:-1]]
        lengths = [(umask[j] == 1).nonzero(as_tuple=False).tolist()[-1][0] + 1 for j in range(len(umask))]
        log_prob, *_ = m([t1, t2, t3, t4], qmask, umask, lengths, au, v, 0)
        return log_prob, torch.cat([label[j][:lengths[j]] for j in range(len(label))])

    head = model.smax_fc if model.smax_fc.out_features == 7 else model.hidfc
    return model, head, batches, forward


def run_digemo(seed, dev):
    from torch.utils.data import DataLoader

    from dataloader import MELDDataset_BERT
    from model import DiGemo
    ck = load(f"runs/MELD_ep50/checkpoints/best_model_MELD_{seed}.pth")
    args = ck["args"]
    args.no_cuda = dev.type != "cuda"
    model = DiGemo(args, [1024, 342, 300], 7)
    sd = ck["model_state_dict"]
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
    ds = MELDDataset_BERT(FEATS, train=False)
    batches = list(DataLoader(ds, batch_size=args.batch_size, collate_fn=ds.collate_fn))

    def forward(m, data):   # as trainer.train_or_eval_model
        t, v, au, qmask, umask, label = [d.to(dev) for d in data[:-1]]
        lens = [(umask[:, j] == 1).nonzero().tolist()[-1][0] + 1 for j in range(umask.size(1))]
        logit, *_ = m(t, v, au, umask, qmask, lens)
        return logit, torch.cat([label[:lens[j], j] for j in range(len(lens))])

    return model, model.fusion_cls_layer, batches, forward


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--repo", required=True, help="clone of the baseline's repository (with its MELD checkpoints)")
    ap.add_argument("--feats", default="feature/meld_multi_features.pkl",
                    help="M3NET / DiGemo: MELD feature pickle of DiGemo (relative to --repo or absolute)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global FEATS
    out = os.path.abspath(args.out)
    repo = os.path.abspath(args.repo)
    FEATS = os.path.join(repo, args.feats)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.chdir(repo)
    sys.path.insert(0, repo)
    model, head, batches, forward = {"corect": run_corect, "m3net": run_m3net, "digemo": run_digemo}[args.model](
        args.seed, dev)
    model.to(dev).eval()
    feats = []
    hook = head.register_forward_hook(lambda m, inp, o: feats.append(inp[0].detach()))
    Z, Y, P = [], [], []
    for b in batches:
        feats.clear()
        scores, gold = forward(model, b)
        assert len(feats) == 1, f"classifier called {len(feats)} times"
        z = feats[0].reshape(-1, feats[0].shape[-1])
        assert len(z) == len(gold) == len(scores), (len(z), len(gold), len(scores))
        pred = scores if scores.dim() == 1 else scores.argmax(-1)   # CORECT returns the predicted labels
        Z.append(z.cpu()); Y.append(gold.cpu()); P.append(pred.cpu())
    hook.remove()
    z, y, p = torch.cat(Z).float().numpy(), torch.cat(Y).numpy(), torch.cat(P).numpy()
    per = f1_score(y, p, average=None, labels=list(range(7)))
    print(f"{args.model} seed {args.seed}: {len(y)} utterances, dim {z.shape[1]}, WA {100 * accuracy_score(y, p):.2f}, "
          f"WF1 {100 * f1_score(y, p, average='weighted'):.2f}, per-class F1 "
          + " ".join(f"{100 * v:.2f}" for v in per))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, z=z, y=y, p=p)


if __name__ == "__main__":
    main()
