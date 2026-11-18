"""Linear probe of every layer dumped by dump_audio_layers.py, to choose the layers to average.

--protocol loso (IEMOCAP, ids 'Ses..'): layers are ranked by leave-one-session-out cross-validation over the
non-test sessions (logistic regression, mean weighted-F1 over the folds): the 12 valid dialogues alone are
too noisy to rank layers; test (trained on all non-test sessions) is printed only for reference.
--protocol split (MELD, or any features with train / valid / test splits): trained on train, ranked on valid
WF1, test printed for reference. Then contiguous windows of layers are tried and the best one is reported.

  python scripts/probe_layers.py --layers feats/iemocap_wavlm_large_layers.npz --data feats/iemocap.pkl
  # + write a copy of --base_feats whose audio is the mean of the chosen layers (same as
  #   extract_features.py --audio_layers <those layers>, without running the model again)
      --base_feats feats/iemocap_rft.pkl --out feats/iemocap_rft_wavlm.pkl
  python scripts/probe_layers.py --layers feats/meld_wavlm_large_layers.npz --data feats/meld.pkl \
      --base_feats feats/meld_rft.pkl --out feats/meld_rft_wavlm.pkl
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


def fit_scores(X, y, tr, *tes):
    """Logistic regression fitted on rows tr -> weighted F1 (%) on each row set of tes."""
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
    return [100 * f1_score(y[te], clf.predict(sc.transform(X[te])), average="weighted") for te in tes]


def probe(X, y, grp, protocol, test_session):
    """-> {'sel': selection score, 'test': reference score}; grp = session (loso) or split name (split)."""
    if protocol == "split":
        v, t = fit_scores(X, y, grp == "train", grp == "valid", grp == "test")
        return {"sel": v, "test": t}
    dev = grp != test_session
    cv = np.mean([fit_scores(X, y, dev & (grp != s), grp == s)[0] for s in np.unique(grp[dev])])
    return {"sel": cv, "test": fit_scores(X, y, dev, ~dev)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True, help="npz from dump_audio_layers.py")
    ap.add_argument("--data", required=True, help="features pickle (labels and dialogue ids)")
    ap.add_argument("--protocol", default="auto", choices=["auto", "loso", "split"],
                    help="auto: loso for IEMOCAP ids ('Ses..'), else split")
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
    protocol = args.protocol
    if protocol == "auto":
        protocol = "loso" if all(d.startswith("Ses") for d in data["dialogues"]) else "split"
    split_of = {did: s for s, ids in data["splits"].items() for did in ids}
    rows, y, grp = [], [], []
    for did, d in data["dialogues"].items():
        for u, lab in zip(d["utt_ids"], d["labels"]):
            if lab >= 0:
                rows.append(row[u]); y.append(lab)
                grp.append(session_of(did) if protocol == "loso" else split_of[did])
    F, y, grp = F[rows], np.array(y), np.array(grp)
    name = "cv" if protocol == "loso" else "valid"

    if args.use_layers:
        a, b = (int(x) for x in args.use_layers.split("-"))
        return write(args, F_all, row, a, b)
    res = []
    for l in range(F.shape[1]):
        r = probe(F[:, l], y, grp, protocol, args.loso_session)
        res.append(r)
        print(f"layer {l:2d} | {name} {r['sel']:.2f} | test {r['test']:.2f}", flush=True)
    l1 = int(np.argmax([r["sel"] for r in res]))
    best = (res[l1]["sel"], (l1, l1, res[l1]["test"]))
    for w in range(2, args.max_window + 1):
        for a in range(F.shape[1] - w + 1):
            if max(res[l]["sel"] for l in range(a, a + w)) < np.sort([r["sel"] for r in res])[-6]:
                continue  # only windows around the good layers
            r = probe(F[:, a: a + w].mean(1), y, grp, protocol, args.loso_session)
            if r["sel"] > best[0]:
                best = (r["sel"], (a, a + w - 1, r["test"]))
                print(f"layers {a}-{a + w - 1} | {name} {r['sel']:.2f} | test {r['test']:.2f}", flush=True)
    a, b, t = best[1]
    print(f"\nbest by {name}: layers {a}-{b} (--audio_layers {','.join(str(l) for l in range(a, b + 1))}) "
          f"| {name} {best[0]:.2f} | test {t:.2f}")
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
