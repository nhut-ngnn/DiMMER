"""Linear probe of every layer dumped by dump_audio_layers.py, to choose the layers to average.

Layers are ranked by leave-one-session-out cross-validation over the non-test sessions (logistic regression,
mean weighted-F1 over the folds): the 12 valid dialogues alone are too noisy to rank layers. Test (trained on
all non-test sessions) is printed only for reference. Then contiguous windows of layers are tried and the
best one (by CV) is reported.

  python scripts/probe_layers.py --layers feats/iemocap_wavlm_large_layers.npz --data feats/iemocap.pkl
  # + write a copy of --base_feats whose audio is the mean of the chosen layers (same as
  #   extract_features.py --audio_layers <those layers>, without running the model again)
      --base_feats feats/iemocap_rft.pkl --out feats/iemocap_rft_wavlm.pkl
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bissm_cl.data import load_features, session_of  # noqa: E402


def fit_score(X, y, tr, te):
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
    return 100 * f1_score(y[te], clf.predict(sc.transform(X[te])), average="weighted")


def probe(X, y, sess, test_session):
    dev = sess != test_session
    cv = np.mean([fit_score(X, y, dev & (sess != s), sess == s) for s in np.unique(sess[dev])])
    return {"cv": cv, "test": fit_score(X, y, dev, ~dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True, help="npz from dump_audio_layers.py")
    ap.add_argument("--data", required=True, help="features pickle (labels and dialogue ids)")
    ap.add_argument("--loso_session", type=int, default=5)
    ap.add_argument("--max_window", type=int, default=8)
    ap.add_argument("--use_layers", default=None, help="e.g. 8-14: skip the search and use these layers")
    ap.add_argument("--base_feats", default=None, help="pickle to copy into --out (default: --data)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    z = np.load(args.layers)
    row = {u: i for i, u in enumerate(z["utt_ids"])}
    F_all = F = z["feats"].astype(np.float32)
    data = load_features(args.data)
    rows, y, sess = [], [], []
    for did, d in data["dialogues"].items():
        for u, lab in zip(d["utt_ids"], d["labels"]):
            if lab >= 0:
                rows.append(row[u]); y.append(lab); sess.append(session_of(did))
    F, y, sess = F[rows], np.array(y), np.array(sess)

    if args.use_layers:
        a, b = (int(x) for x in args.use_layers.split("-"))
        return write(args, F_all, row, a, b)
    res = []
    for l in range(F.shape[1]):
        r = probe(F[:, l], y, sess, args.loso_session)
        res.append(r)
        print(f"layer {l:2d} | cv {r['cv']:.2f} | test {r['test']:.2f}", flush=True)
    l1 = int(np.argmax([r["cv"] for r in res]))
    best = (res[l1]["cv"], (l1, l1, res[l1]["test"]))
    for w in range(2, args.max_window + 1):
        for a in range(F.shape[1] - w + 1):
            if max(res[l]["cv"] for l in range(a, a + w)) < np.sort([r["cv"] for r in res])[-6]:
                continue  # only windows around the good layers
            r = probe(F[:, a: a + w].mean(1), y, sess, args.loso_session)
            if r["cv"] > best[0]:
                best = (r["cv"], (a, a + w - 1, r["test"]))
                print(f"layers {a}-{a + w - 1} | cv {r['cv']:.2f} | test {r['test']:.2f}", flush=True)
    a, b, t = best[1]
    print(f"\nbest by cv: layers {a}-{b} (--audio_layers {','.join(str(l) for l in range(a, b + 1))}) "
          f"| cv {best[0]:.2f} | test {t:.2f}")
    write(args, F_all, row, a, b)


def write(args, F, row, a, b):
    if not args.out:
        return
    with open(args.base_feats or args.data, "rb") as f:
        data = pickle.load(f)
    out = copy.copy(data)
    out["dialogues"] = {did: {**d, "audio": F[[row[u] for u in d["utt_ids"]], a: b + 1].mean(1)}
                        for did, d in data["dialogues"].items()}
    out["dims"] = {**data["dims"], "audio": int(F.shape[-1])}
    out["encoders"] = {**data.get("encoders", {}), "audio_layers": f"{args.layers}:{a}-{b}"}
    with open(args.out, "wb") as f:
        pickle.dump(out, f)
    print("saved", args.out, "| dims", out["dims"])


if __name__ == "__main__":
    main()
