"""Cross-fitted DiMMER predictions for the LLM stacker (scripts/train_llm_stack.py).

  # 1) features without the test session (fold models must never see session 5)
  python scripts/crossfit_dimmer.py prep --data feats/iemocap4_rft_aft.pkl --out feats/iemocap4_rft_aft_s1-4.pkl
  # 2) for k in 1..4: python scripts/train.py --data feats/iemocap4_rft_aft_s1-4.pkl --loso_session k --tag cf_k<k> ...
  # 3) collect: train dialogues <- the fold model that held their session out (out-of-fold);
  #             valid / test dialogues <- the full model (scripts/train.py on sessions 1-4, which never saw them)
  python scripts/crossfit_dimmer.py collect --data feats/iemocap4_rft_aft.pkl --runs runs/crossfit --seed 0 \
      --full runs/upgrade --full_tag iemo4_rft_aft --fold_tag cf --out feats/iemocap4_cf_seed0.pkl
Stores dialogues[id]["dimmer_probs"] = {"x","t","a","v"} -> (N, C) softmax probabilities.
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dimmer import DiMMER, DiMMERConfig  # noqa: E402
from dimmer.data import DialogueDataset, collate, load_features, loso_ids, session_of  # noqa: E402


def one(pattern):
    hits = sorted(glob.glob(pattern))
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


@torch.no_grad()
def predict(run_dir, data, ids, dev):
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model = DiMMER(DiMMERConfig(**ck["cfg"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    out = {}
    for did in ids:
        b = {k: v.to(dev) for k, v in collate([DialogueDataset(data, [did])[0]]).items()}
        lg = model({m: b[m] for m in "tav"}, b["speakers"], b["mask"])
        n = int(b["mask"].sum())
        out[did] = {h: lg[h][0, :n].float().softmax(-1).cpu().numpy() for h in ("x",) + model.mods}
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test_session", type=int, default=5)
    c = sub.add_parser("collect")
    c.add_argument("--data", required=True)
    c.add_argument("--runs", required=True, help="directory of the fold runs")
    c.add_argument("--fold_tag", default="cf")
    c.add_argument("--full", required=True, help="directory of the full-model runs")
    c.add_argument("--full_tag", required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--test_session", type=int, default=5)
    c.add_argument("--valid_ratio", type=float, default=0.1)
    c.add_argument("--split_seed", type=int, default=0)
    args = ap.parse_args()
    data = load_features(args.data)

    if args.cmd == "prep":
        keep = {d: x for d, x in data["dialogues"].items() if session_of(d) != args.test_session}
        out = dict(data, dialogues=keep, splits={k: [d for d in v if d in keep] for k, v in data["splits"].items()})
        pickle.dump(out, open(args.out, "wb"))
        print(f"saved {args.out}: {len(keep)} dialogues (session {args.test_session} removed)")
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = loso_ids(data["dialogues"], args.test_session, args.valid_ratio, args.split_seed)
    full = one(os.path.join(args.full, f"iemocap_{args.full_tag}_seed{args.seed}_*"))
    probs = predict(full, data, va + te, dev)
    for k in sorted({session_of(d) for d in tr}):
        fold = one(os.path.join(args.runs, f"iemocap_{args.fold_tag}_k{k}_seed{args.seed}_*"))
        probs.update(predict(fold, data, [d for d in tr if session_of(d) == k], dev))
    assert set(probs) == set(tr + va + te)
    for d, x in data["dialogues"].items():
        x["dimmer_probs"] = probs[d]
    pickle.dump(data, open(args.out, "wb"))
    from sklearn.metrics import f1_score
    for name, ids in (("train (out-of-fold)", tr), ("valid (full model)", va), ("test (full model)", te)):
        y = np.concatenate([np.array(data["dialogues"][d]["labels"]) for d in ids])
        p = np.concatenate([probs[d]["x"] for d in ids]).argmax(1)
        print(f"DiMMER {name}: WF1 {100 * f1_score(y[y >= 0], p[y >= 0], average='weighted'):.2f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
