"""Sanity tests. Run:  python -m pytest -q tests   (or)  python tests/test_all.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dimmer import DiMMER, DiMMERConfig, MultiOptimizer, dimmer_loss  # noqa: E402
from dimmer.data import collate, loso_ids  # noqa: E402
from dimmer.mamba2 import Mamba2Torch, ssd_chunked, ssd_sequential_reference  # noqa: E402
from dimmer.modules import flip_padded  # noqa: E402

torch.manual_seed(0)


def small_cfg(**kw):
    base = dict(d_text=24, d_audio=20, d_visual=16, d_model=32, d_ffn=32, n_heads=4,
                n_classes=6, n_speakers=3, dropout=0.1, d_state=16, headdim=8,
                chunk_size=8, ssm_backend="torch")
    base.update(kw)
    return DiMMERConfig(**base)


def rand_dialogue(cfg, n):
    return {"t": torch.randn(n, cfg.d_text), "a": torch.randn(n, cfg.d_audio),
            "v": torch.randn(n, cfg.d_visual),
            "speakers": torch.randint(0, cfg.n_speakers, (n,)),
            "labels": torch.randint(0, cfg.n_classes, (n,))}


def test_ssd_matches_sequential():
    b, L, h, p, n = 2, 37, 3, 4, 5            # L not a multiple of chunk
    X = torch.randn(b, L, h, p, dtype=torch.float64)
    A = -torch.rand(b, L, h, dtype=torch.float64)
    B = torch.randn(b, L, h, n, dtype=torch.float64)
    C = torch.randn(b, L, h, n, dtype=torch.float64)
    y1 = ssd_chunked(X, A, B, C, chunk_size=8)
    y2 = ssd_sequential_reference(X, A, B, C)
    assert torch.allclose(y1, y2, atol=1e-9), (y1 - y2).abs().max()


def test_mamba2_causal_and_grad():
    m = Mamba2Torch(32, d_state=16, headdim=8, chunk_size=8)
    x = torch.randn(2, 20, 32, requires_grad=True)
    y = m(x)
    # causality: changing the future must not change the past
    x2 = x.detach().clone()
    x2[:, 10:] += 5
    assert torch.allclose(m(x2)[:, :10], y[:, :10].detach(), atol=1e-5)
    y.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_flip_padded():
    x = torch.arange(10).float().view(2, 5, 1)
    lengths = torch.tensor([3, 5])
    f = flip_padded(x, lengths)
    assert f[0, :, 0].tolist() == [2, 1, 0, 3, 4]
    assert f[1, :, 0].tolist() == [9, 8, 7, 6, 5]
    assert torch.equal(flip_padded(f, lengths), x)


def test_padding_invariance():
    """A dialogue must get identical logits alone and when padded inside a batch."""
    cfg = small_cfg()
    model = DiMMER(cfg).eval()
    d_short, d_long = rand_dialogue(cfg, 7), rand_dialogue(cfg, 19)
    alone = collate([d_short])
    batch = collate([d_short, d_long])
    with torch.no_grad():
        la = model({m: alone[m] for m in "tav"}, alone["speakers"], alone["mask"])
        lb = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
    for k in la:
        assert torch.allclose(la[k][0], lb[k][0, :7], atol=1e-5), k


def test_bidirectional_context():
    """Bi-SSM must see future utterances: changing the last utterance changes the first output."""
    cfg = small_cfg()
    model = DiMMER(cfg).eval()
    d = collate([rand_dialogue(cfg, 10)])
    with torch.no_grad():
        y1 = model({m: d[m] for m in "tav"}, d["speakers"], d["mask"])["t"][0, 0]
        d["t"][0, -1] += 3.0 * torch.randn(cfg.d_text)   # not a constant: input LN would cancel it
        y2 = model({m: d[m] for m in "tav"}, d["speakers"], d["mask"])["t"][0, 0]
    assert not torch.allclose(y1, y2)


def test_train_step_all_groups_get_grads():
    cfg = small_cfg()
    model = DiMMER(cfg)
    opt = MultiOptimizer(model, lr=1e-3)
    assert set(opt.opts) == {"t", "a", "v", "fusion"}
    # every parameter belongs to exactly one group
    n_grouped = sum(len(v) for v in opt.groups.values())
    assert n_grouped == len(list(model.parameters()))
    batch = collate([rand_dialogue(cfg, n) for n in (5, 12, 9)])
    logits = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
    loss, parts = dimmer_loss(logits, batch["labels"], batch["mask"], tau=10.0)
    opt.zero_grad()
    loss.backward()
    norms = opt.grad_norms()
    assert all(v > 0 and np.isfinite(v) for v in norms.values()), norms
    opt.step()
    assert set(parts) == {"task", "ce_t", "ce_a", "ce_v", "cl_t", "cl_a", "cl_v"}


def test_modality_dropout_only_in_training():
    cfg = small_cfg(modality_dropout=1.0)
    model, ref = DiMMER(cfg), DiMMER(small_cfg())
    ref.load_state_dict(model.state_dict())
    d = collate([rand_dialogue(cfg, n) for n in (6, 9)])
    with torch.no_grad():
        a = model.eval()({m: d[m] for m in "tav"}, d["speakers"], d["mask"])
        b = ref.eval()({m: d[m] for m in "tav"}, d["speakers"], d["mask"])
    assert all(torch.allclose(a[k], b[k]) for k in a)
    logits = model.train()({m: d[m] for m in "tav"}, d["speakers"], d["mask"])
    loss, _ = dimmer_loss(logits, d["labels"], d["mask"], label_smoothing=0.1)
    loss.backward()
    assert torch.isfinite(loss)


def test_modality_subsets():
    """Ablation: only the chosen branches are built and trained; the loss covers only their heads."""
    for mods in (("t",), ("a", "v"), ("t", "a", "v")):
        cfg = small_cfg(modalities=mods)
        model = DiMMER(cfg)
        opt = MultiOptimizer(model, lr=1e-3)
        assert set(opt.opts) == set(mods) | {"fusion"}
        d = collate([rand_dialogue(cfg, n) for n in (5, 9)])
        logits = model({m: d[m] for m in "tav"}, d["speakers"], d["mask"])
        assert set(logits) == set(mods) | {"x"}
        loss, parts = dimmer_loss(logits, d["labels"], d["mask"])
        assert set(parts) == {"task"} | {f"{k}_{m}" for k in ("ce", "cl") for m in mods}
        loss.backward()
        assert all(v > 0 for v in opt.grad_norms().values())


def test_module_ablations():
    """Each module ablation builds, trains, and leaves no unused parameter."""
    for kw in ({"use_ssm": False}, {"bidirectional": False}, {"use_ffn": False}, {"n_lrbm_layers": 0},
               {"use_mcaf": False}, {"use_pe": False}, {"use_speaker": False}):
        cfg = small_cfg(**kw)
        model = DiMMER(cfg)
        d = collate([rand_dialogue(cfg, n) for n in (5, 9)])
        logits = model({m: d[m] for m in "tav"}, d["speakers"], d["mask"])
        loss, _ = dimmer_loss(logits, d["labels"], d["mask"])
        loss.backward()
        assert all(p.grad is not None for p in model.parameters()), kw


def test_graph_modes():
    """The multimodal graph (pre / post, with and without speaker relations): padding invariance, every parameter
    gets a gradient, and the window restricts context (an utterance outside it cannot change the output)."""
    for kw in ({"graph": "pre"}, {"graph": "post"}, {"graph": "pre", "graph_speaker": True}):
        cfg = small_cfg(**kw)
        model = DiMMER(cfg).eval()
        d_short, d_long = rand_dialogue(cfg, 7), rand_dialogue(cfg, 19)
        alone, batch = collate([d_short]), collate([d_short, d_long])
        with torch.no_grad():
            la = model({m: alone[m] for m in "tav"}, alone["speakers"], alone["mask"])
            lb = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
        for k in la:
            assert torch.allclose(la[k][0], lb[k][0, :7], atol=1e-5), (kw, k)
        model.train()
        logits = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
        loss, _ = dimmer_loss(logits, batch["labels"], batch["mask"])
        loss.backward()
        assert all(p.grad is not None for p in model.parameters()), kw
    from dimmer.graph import MultimodalGraph
    g = MultimodalGraph(8, 3, wp=2, wf=1, heads=2, dropout=0.0).eval()
    H = [torch.randn(1, 10, 8) for _ in range(3)]
    mask = torch.ones(1, 10, dtype=torch.bool)
    spk = torch.zeros(1, 10, dtype=torch.long)
    H2 = [h.clone() for h in H]
    H2[0][0, 9] += 5.0                      # reaches i >= 9 - wf = 8 in one hop, i >= 7 in two
    with torch.no_grad():
        o1, o2 = g(H, spk, mask), g(H2, spk, mask)
    assert all(torch.allclose(a[0, :5], b[0, :5], atol=1e-6) for a, b in zip(o1, o2))
    assert not torch.allclose(o1[0][0, 8], o2[0][0, 8])


def test_regularizers():
    """SupCon: perfectly clustered states score lower than shuffled ones; OGM slows only the dominant branch;
    SAM returns the weights to where they were."""
    from dimmer.regularizers import SAM, ogm_coefficients, rdrop_kl, supcon
    y = torch.tensor([[0, 0, 1, 1, 2, 2]])
    mask = torch.ones(1, 6, dtype=torch.bool)
    good = torch.nn.functional.one_hot(y, 3).float() * 5 + 0.01 * torch.randn(1, 6, 3)
    bad = torch.randn(1, 6, 3)
    assert supcon(good, y, mask) < supcon(bad, y, mask)
    z = torch.zeros(1, 6, 3)
    strong = torch.nn.functional.one_hot(y, 3).float() * 10
    k = ogm_coefficients({"t": strong, "a": z, "v": z}, y, mask, ("t", "a", "v"), alpha=0.5)
    assert k["t"] < 1.0 and k["a"] == 1.0 and k["v"] == 1.0
    assert rdrop_kl(strong, strong, y, mask).abs() < 1e-6
    lin = torch.nn.Linear(3, 3)
    w0 = lin.weight.detach().clone()
    sam = SAM(lin.parameters(), rho=0.1)
    lin(torch.randn(4, 3)).pow(2).sum().backward()
    sam.first_step()
    assert not torch.allclose(lin.weight, w0)
    sam.second_step()
    assert torch.allclose(lin.weight, w0)


def test_overfit_tiny():
    torch.manual_seed(1)
    cfg = small_cfg(dropout=0.0)
    model = DiMMER(cfg)
    opt = MultiOptimizer(model, lr=3e-3)
    batch = collate([rand_dialogue(cfg, n) for n in (6, 8)])
    for _ in range(150):
        logits = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
        loss, _ = dimmer_loss(logits, batch["labels"], batch["mask"])
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])["x"].argmax(-1)
    acc = (pred[batch["mask"]] == batch["labels"][batch["mask"]]).float().mean().item()
    assert acc > 0.95, acc


def test_loso_ids():
    ids = [f"Ses0{s}{g}_impro0{i}" for s in range(1, 6) for g in "FM" for i in range(1, 3)]
    train, valid, test = loso_ids(ids, 5, valid_ratio=0.25)
    assert len(test) == 4 and all(d.startswith("Ses05") for d in test)
    assert len(valid) == 4 and not any(d.startswith("Ses05") for d in train + valid)
    assert sorted(train + valid + test) == sorted(ids)


def test_encoders_tiny_random():
    """Exercise the BERT / Wav2Vec2 / CLIP wrappers with tiny random weights (no download)."""
    from PIL import Image
    from transformers import (BertConfig, BertModel, BertTokenizer, CLIPImageProcessor,
                              CLIPVisionConfig, CLIPVisionModelWithProjection, Wav2Vec2Config,
                              Wav2Vec2FeatureExtractor, Wav2Vec2Model)

    from dimmer.encoders import BertTextEncoder, ClipVisualEncoder, Wav2Vec2AudioEncoder

    with tempfile.TemporaryDirectory() as td:
        vocab = os.path.join(td, "vocab.txt")
        with open(vocab, "w") as f:
            f.write("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "i", "am", "happy", "sad"]))
        tok = BertTokenizer(vocab)
    bert = BertModel(BertConfig(vocab_size=9, hidden_size=32, num_hidden_layers=2,
                                num_attention_heads=4, intermediate_size=64))
    te = BertTextEncoder(model=bert, tokenizer=tok, pooling="mean", layers=(-1, -2))
    assert te(["i am happy", "sad"]).shape == (2, 32)
    assert not any(p.requires_grad for p in te.model.parameters())

    w2v = Wav2Vec2Model(Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                       intermediate_size=64, conv_dim=(32,) * 7,
                                       num_conv_pos_embeddings=16))
    ae = Wav2Vec2AudioEncoder(model=w2v, feature_extractor=Wav2Vec2FeatureExtractor())
    assert ae([np.random.randn(16000), np.random.randn(8000)]).shape == (2, 32)

    clip = CLIPVisionModelWithProjection(CLIPVisionConfig(hidden_size=32, intermediate_size=64,
                                                          num_hidden_layers=2, num_attention_heads=4,
                                                          image_size=32, patch_size=8,
                                                          projection_dim=16))
    proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    ve = ClipVisualEncoder(model=clip, processor=proc)
    img = Image.fromarray((np.random.rand(48, 48, 3) * 255).astype("uint8"))
    out = ve([[img, img, img], [], [img]])
    assert out.shape == (3, 16) and out[1].abs().sum() == 0
    ve = ClipVisualEncoder(model=clip, processor=proc, embed="pooled")
    assert ve.dim == 32 and ve([[img], [img, img]]).shape == (2, 32)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)


def test_crf():
    """Speaker CRF: log Z, the gold-path NLL (with an unlabelled utterance marginalised) and the marginals match
    brute-force enumeration; padding does not change them; DiMMER with crf trains end to end."""
    import itertools
    from dimmer.crf import SpeakerCRF
    torch.manual_seed(0)
    C, n = 3, 4
    crf = SpeakerCRF(C)
    with torch.no_grad():
        crf.trans.normal_()
    e = torch.randn(1, n, C)
    spk = torch.tensor([[0, 0, 1, 0]])
    y = torch.tensor([[2, -1, 0, 1]])
    mask = torch.ones(1, n, dtype=torch.bool)

    def score(path):
        s = sum(e[0, t, c] for t, c in enumerate(path))
        for t in range(1, n):
            s = s + crf.trans[int(spk[0, t] == spk[0, t - 1]), path[t - 1], path[t]]
        return s
    paths = list(itertools.product(range(C), repeat=n))
    S = torch.stack([score(p) for p in paths])
    logz = torch.logsumexp(S, 0)
    ok = [i for i, p in enumerate(paths) if all(y[0, t] < 0 or p[t] == y[0, t] for t in range(n))]
    nll_bf = (logz - torch.logsumexp(S[ok], 0)) / 3
    assert torch.allclose(crf.nll(e, spk, y, mask), nll_bf, atol=1e-4)
    marg = crf.marginals(e, spk, mask).exp()[0]
    P = (S - logz).exp()
    for t in range(n):
        bf = torch.stack([P[[i for i, p in enumerate(paths) if p[t] == c]].sum() for c in range(C)])
        assert torch.allclose(marg[t], bf, atol=1e-4), t
    # padding: the same dialogue next to a longer one
    e2 = torch.cat([torch.cat([e, torch.randn(1, 3, C)], 1), torch.randn(1, n + 3, C)])
    spk2 = torch.cat([torch.cat([spk, torch.zeros(1, 3, dtype=torch.long)], 1), torch.zeros(1, n + 3, dtype=torch.long)])
    m2 = torch.ones(2, n + 3, dtype=torch.bool)
    m2[0, n:] = False
    assert torch.allclose(crf.marginals(e2, spk2, m2)[0, :n].exp(), marg, atol=1e-5)
    # end to end
    cfg = small_cfg(crf=True, graph="pre")
    model = DiMMER(cfg).train()
    batch = collate([rand_dialogue(cfg, 7), rand_dialogue(cfg, 11)])
    logits = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
    loss, _ = dimmer_loss(logits, batch["labels"], batch["mask"])
    loss = loss + model.crf.nll(logits["x"], batch["speakers"], batch["labels"], batch["mask"])
    loss.backward()
    assert model.crf.trans.grad is not None and model.crf.trans.grad.abs().sum() > 0
    assert "crf" in model.branch_parameters()


def test_crf_dyn():
    """Dynamic CRF: starts equal to the static CRF (W = 0); with random W, log Z and the marginals match brute-force
    enumeration with the per-step transitions A_t; padding invariance; the content path gets gradients."""
    import itertools
    from dimmer.crf import SpeakerCRF
    torch.manual_seed(1)
    C, n, d = 3, 4, 5
    crf = SpeakerCRF(C, d).eval()
    e, h = torch.randn(1, n, C), torch.randn(1, n, d)
    spk = torch.tensor([[0, 1, 1, 0]])
    mask = torch.ones(1, n, dtype=torch.bool)
    assert torch.allclose(crf.marginals(e, spk, mask, h), crf.marginals(e, spk, mask), atol=1e-6)
    with torch.no_grad():
        crf.trans.normal_()
        crf.dyn.weight.normal_()
    A = crf._transitions(spk, h)[0]
    paths = list(itertools.product(range(C), repeat=n))
    S = torch.stack([sum(e[0, t, c] for t, c in enumerate(p)) + sum(A[t, p[t - 1], p[t]] for t in range(1, n))
                     for p in paths])
    logz = torch.logsumexp(S, 0)
    P = (S - logz).exp()
    marg = crf.marginals(e, spk, mask, h).exp()[0]
    for t in range(n):
        bf = torch.stack([P[[i for i, p in enumerate(paths) if p[t] == c]].sum() for c in range(C)])
        assert torch.allclose(marg[t], bf, atol=1e-4), t
    y = torch.tensor([[1, -1, 0, 2]])
    ok = [i for i, p in enumerate(paths) if all(y[0, t] < 0 or p[t] == y[0, t] for t in range(n))]
    assert torch.allclose(crf.nll(e, spk, y, mask, h), (logz - torch.logsumexp(S[ok], 0)) / 3, atol=1e-4)
    e2, h2 = torch.cat([e, torch.randn(1, 2, C)], 1), torch.cat([h, torch.randn(1, 2, d)], 1)
    m2 = torch.ones(1, n + 2, dtype=torch.bool)
    m2[0, n:] = False
    spk2 = torch.cat([spk, torch.zeros(1, 2, dtype=torch.long)], 1)
    assert torch.allclose(crf.marginals(e2, spk2, m2, h2)[0, :n].exp(), marg, atol=1e-5)
    cfg = small_cfg(crf=True, crf_dyn=True, graph="pre")
    model = DiMMER(cfg).train()
    batch = collate([rand_dialogue(cfg, 7), rand_dialogue(cfg, 11)])
    logits = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
    loss = model.crf.nll(logits["x"], batch["speakers"], batch["labels"], batch["mask"], logits["crf_h"])
    loss.backward()
    assert model.crf.dyn.weight.grad.abs().sum() > 0


def test_text_views():
    """Gated multi-view text: gates sum to 1, padding invariance, every parameter gets a gradient, view dropout
    zeroes dropped views' gates and always keeps one, and test time ignores view_drop."""
    from dimmer.views import MultiViewText
    cfg = small_cfg(text_views=4, view_drop=0.5, crf=True)
    model = DiMMER(cfg).eval()
    d_short, d_long = rand_dialogue(cfg, 7), rand_dialogue(cfg, 13)
    alone, batch = collate([d_short]), collate([d_short, d_long])
    with torch.no_grad():
        la, aux = model({m: alone[m] for m in "tav"}, alone["speakers"], alone["mask"], return_features=True)
        lb = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
    assert torch.allclose(aux["gates"]["text_views"].sum(-1), torch.ones(1, 7), atol=1e-5)
    for k in la:
        assert torch.allclose(la[k][0], lb[k][0, :7], atol=1e-5), k
    model.train()
    logits = model({m: batch[m] for m in "tav"}, batch["speakers"], batch["mask"])
    loss, _ = dimmer_loss(logits, batch["labels"], batch["mask"])
    (loss + model.crf.nll(logits["x"], batch["speakers"], batch["labels"], batch["mask"])).backward()
    assert all(p.grad is not None for p in model.parameters())
    assert "proj" not in [n.split(".")[0] + n.split(".")[1] for n, _ in model.named_parameters() if n.startswith("proj.t")]
    mv = MultiViewText(12, 4, 8, view_drop=0.9).train()
    _, pi = mv(torch.randn(3, 50, 12))
    assert ((pi > 0).sum(-1) >= 1).all() and (pi == 0).any()
    assert torch.allclose(pi.sum(-1), torch.ones(3, 50), atol=1e-5)


def test_aux_losses():
    """CCC loss is 0 for a perfect prediction and ignores NaN targets; the shift loss only scores consecutive
    labelled pairs; the auxiliary heads train end to end and do not change the emotion logits."""
    from dimmer.aux import aux_losses, ccc_loss
    t = torch.randn(1, 6, 3)
    m = torch.ones(1, 6, dtype=torch.bool)
    assert ccc_loss(t.clone(), t, m).abs() < 1e-5
    t2 = t.clone()
    t2[0, 2] = float("nan")
    assert torch.isfinite(ccc_loss(torch.randn(1, 6, 3), t2, m))
    cfg = small_cfg(aux_vad=True, aux_shift=True, crf=True)
    model = DiMMER(cfg).train()
    batch = collate([rand_dialogue(cfg, 7), rand_dialogue(cfg, 11)])
    batch["vad"] = torch.randn(2, 11, 3)
    out = model({k: batch[k] for k in "tav"}, batch["speakers"], batch["mask"])
    al = aux_losses(out, batch)
    assert set(al) == {"aff", "shift"} and all(torch.isfinite(v) for v in al.values())
    loss, _ = dimmer_loss(out, batch["labels"], batch["mask"])
    (loss + al["aff"] + al["shift"]).backward()
    assert all(p.grad is not None for p in model.aux.parameters())
    sent_cfg = small_cfg(aux_sent=True)
    out = DiMMER(sent_cfg)({k: batch[k] for k in "tav"}, batch["speakers"], batch["mask"])
    batch["sent"] = torch.randint(0, 3, (2, 11))
    assert "aff" in aux_losses(out, {k: v for k, v in batch.items() if k != "vad"})


def test_crop():
    """Sub-dialogue crop: aligned contiguous slices of every per-utterance field, length >= crop_min * n."""
    import random
    from dimmer.data import DialogueDataset
    n = 10
    x = {"text": np.arange(n)[:, None] * np.ones((1, 3)), "audio": np.arange(n)[:, None] * np.ones((1, 2)),
         "visual": np.arange(n)[:, None] * np.ones((1, 2)), "speakers": list(range(n)), "labels": list(range(n)),
         "vad": np.arange(n)[:, None] * np.ones((1, 3))}
    ds = DialogueDataset({"dialogues": {"d": x}}, ["d"], crop=1.0, crop_min=0.5)
    random.seed(0)
    lens = set()
    for _ in range(50):
        o = ds[0]
        k = o["labels"].numel()
        lens.add(k)
        assert k >= 5
        s0 = int(o["labels"][0])
        for key in ("t", "a", "v", "vad", "speakers"):
            assert torch.equal(o[key].reshape(k, -1)[:, 0].long(), torch.arange(s0, s0 + k)), key
    assert len(lens) > 1
    assert DialogueDataset({"dialogues": {"d": x}}, ["d"])[0]["labels"].numel() == n
