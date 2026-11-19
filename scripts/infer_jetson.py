"""Inference + complexity on the IEMOCAP test set (Session 5, 31 dialogues) for DiMMER (BiSSM-CL, this repo) and
the baselines M3NET, CORECT and DiGemo, from the self-contained bundle in this repo (copy the whole folder to the
Jetson Orin and run there):

  weights/<model>/...            checkpoints (seed 260)
  data/iemocap_test/*.pkl        the test split, in each model's own feature format
  baselines/{m3net,corect,digemo}/   model code of the baselines (unchanged copies of their repos)

Per model it reports: test WA / UA / WF1 (+ per-class F1), #parameters, FLOPs per dialogue (matmul / conv FLOPs
counted by torch.profiler with cuDNN off, so they do not depend on the device), latency per dialogue (batch = 1 dialogue, after warm-up, inputs already on the device),
time per utterance, throughput (utterances / s), peak GPU memory and energy (J): the whole test set is run
repeatedly for >= --energy_min_s seconds while a background thread samples the board power (Jetson: INA3221 rails
in sysfs, --power_rail, default VDD_IN = total module input; desktop GPUs: NVML energy counter if pynvml is
installed); reported per test-set pass, per dialogue and per utterance, total and dynamic (minus idle power, which is
measured for --idle_s seconds first).

  python scripts/infer_jetson.py                                   # all models, cuda if available
  python scripts/infer_jetson.py --models dimmer,corect --device cpu --repeats 3
  python scripts/infer_jetson.py --out results/jetson_orin.json

On the Jetson, fix the clocks first for stable timings:  sudo nvpmodel -m 0 && sudo jetson_clocks
Requirements: torch, torch_geometric (M3NET, CORECT), numpy, scipy, scikit-learn.
Each model runs in its own process (M3NET and DiGemo both have a module called `model`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import platform
import re
import statistics
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "iemocap_test")
WEIGHTS = os.path.join(ROOT, "weights")
LABELS = ["hap", "sad", "neu", "ang", "exc", "fru"]
MODELS = ("dimmer", "m3net", "corect", "digemo")


def load_ckpt(torch, path):
    """torch >= 2.6 loads with weights_only=True by default, which rejects the argparse.Namespace stored in the
    baseline checkpoints; these files are our own, so load them fully (torch 1.x has no weights_only argument)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class PowerMonitor:
    """Power in W, sampled in a background thread; stop() -> energy (J, trapezoid rule), mean power (W), seconds.

    Jetson: INA3221 rails of the board in sysfs (hwmon 'ina3221': in<N>_label + in<N>_input (mV) + curr<N>_input
    (mA), or power<N>_input (uW)). Elsewhere: NVML total-energy counter of the GPU (pynvml), if available.
    """

    def __init__(self, rail="VDD_IN", period=0.01, sysfs="/sys"):
        self.period, self.read, self.source = period, None, None
        rails = self._ina3221_rails(sysfs)
        if rails:
            name = rail if rail in rails else next(iter(rails))
            self.source, self.rail, self.read = "ina3221", name, rails[name]
            self.all_rails = sorted(rails)
            return
        try:   # desktop GPUs: energy counter (mJ) of the first visible GPU
            import pynvml

            pynvml.nvmlInit()
            idx = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0])
            h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(h)          # raises if unsupported (e.g. Kepler)
            self.source, self.rail, self.nvml = "nvml", pynvml.nvmlDeviceGetName(h), (pynvml, h)
            self.all_rails = [self.rail]
        except Exception:
            pass

    @staticmethod
    def _ina3221_rails(sysfs):
        def rd(path):
            with open(path) as f:
                return f.read().strip()
        rails = {}
        dirs = set(glob.glob(f"{sysfs}/class/hwmon/hwmon*") + glob.glob(f"{sysfs}/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"))
        for hw in sorted(dirs):
            try:
                if "ina3221" not in rd(f"{hw}/name"):
                    continue
            except OSError:
                continue
            for lab in glob.glob(f"{hw}/in*_label"):
                i, label = re.search(r"in(\d+)_label$", lab).group(1), rd(lab)
                v, c, pw = f"{hw}/in{i}_input", f"{hw}/curr{i}_input", f"{hw}/power{i}_input"
                if os.path.exists(pw):
                    rails[label] = (lambda pw=pw: float(rd(pw)) / 1e6)
                elif os.path.exists(v) and os.path.exists(c):
                    rails[label] = (lambda v=v, c=c: float(rd(v)) * float(rd(c)) / 1e6)
        return rails

    @property
    def available(self):
        return self.source is not None

    def start(self):
        self.samples, self.stop_flag = [], threading.Event()
        self.t0 = time.perf_counter()
        if self.source == "nvml":
            pynvml, h = self.nvml
            self.e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
            return
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.stop_flag.is_set():
            self.samples.append((time.perf_counter(), self.read()))
            time.sleep(self.period)

    def stop(self):
        dt = time.perf_counter() - self.t0
        if self.source == "nvml":
            pynvml, h = self.nvml
            e = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - self.e0) / 1000.0
            return e, e / dt, dt, None
        self.stop_flag.set(); self.thread.join()
        ts, ps = zip(*self.samples) if len(self.samples) > 1 else ((self.t0, self.t0 + dt), (self.read(),) * 2)
        e = float((getattr(np, "trapezoid", None) or np.trapz)(ps, ts))   # np.trapz is deprecated in NumPy 2
        return e, e / (ts[-1] - ts[0]), dt, len(self.samples)


# --------------------------------------------------------------------------- #
# Model builders: each returns (model, batches, forward, acc_batches, make_long) where batches is a list of
# per-dialogue inputs already on the device (used for timing and FLOPs), forward(model, batch) -> (predicted, gold
# labels) of the batch's utterances, acc_batches (None = batches) are the batches used for WA / UA / WF1, and
# make_long(L) builds one dialogue of exactly L utterances (test dialogues concatenated in turn, then cut) for the
# latency-vs-dialogue-length measurement (--lengths).
# --------------------------------------------------------------------------- #
def _first_n(items, n, length):
    """Items taken in turn (cycling) until their total length reaches n -> list of (item, how many to keep)."""
    out, total, i = [], 0, 0
    while total < n:
        it = items[i % len(items)]
        k = min(length(it), n - total)
        out.append((it, k)); total += k; i += 1
    return out


def build_dimmer(torch, dev):
    sys.path.insert(0, ROOT)
    from bissm_cl import BiSSMCL, BiSSMCLConfig
    from bissm_cl.data import DialogueDataset, collate

    ck = load_ckpt(torch, os.path.join(WEIGHTS, "dimmer", "dimmer_iemocap_seed260.pth"))
    model = BiSSMCL(BiSSMCLConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    data = pickle.load(open(os.path.join(DATA, "dimmer_iemocap_test.pkl"), "rb"))
    ds = DialogueDataset(data, data["splits"]["test"])
    batches = [{k: v.to(dev) for k, v in collate([ds[i]]).items()} for i in range(len(ds))]

    def forward(m, b):
        logits = m({k: b[k] for k in "tav"}, b["speakers"], b["mask"])
        valid = b["mask"] & (b["labels"] >= 0)
        return logits["x"].argmax(-1)[valid], b["labels"][valid]

    items = [ds[i] for i in range(len(ds))]

    def make_long(n):
        parts = _first_n(items, n, lambda it: len(it["labels"]))
        it = {k: torch.cat([p[k][:c] for p, c in parts]) for k in items[0]}
        return {k: v.to(dev) for k, v in collate([it]).items()}

    return model, batches, forward, None, make_long


def _digemo_m3net_dialogues(torch):
    (_, spk, lab, r1, r2, r3, r4, aud, vis, _, _, test) = pickle.load(
        open(os.path.join(DATA, "digemo_m3net_iemocap_test.pkl"), "rb"), encoding="latin1")
    for v in test:   # one dialogue, seq-first (L, 1, D) like the repos' pad_sequence collate
        f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32).unsqueeze(1)  # noqa: E731
        qmask = f([[1, 0] if s == "M" else [0, 1] for s in spk[v]])
        yield {"r": [f(r1[v]), f(r2[v]), f(r3[v]), f(r4[v])], "v": f(vis[v]), "a": f(aud[v]), "qmask": qmask,
               "label": torch.tensor(lab[v], dtype=torch.long), "n": len(lab[v])}


def _long_digemo_m3net(torch, dialogues, n):
    parts = _first_n(dialogues, n, lambda d: d["n"])
    cat = lambda key: torch.cat([d[key][:c] for d, c in parts])  # noqa: E731
    return {"r": [torch.cat([d["r"][j][:c] for d, c in parts]) for j in range(4)], "v": cat("v"), "a": cat("a"),
            "qmask": cat("qmask"), "label": cat("label"), "n": n}


def build_m3net(torch, dev):
    sys.path.insert(0, os.path.join(ROOT, "baselines", "m3net"))
    from model import Model

    ck = load_ckpt(torch, os.path.join(WEIGHTS, "m3net", "m3net_iemocap_seed260.pth"))
    a = argparse.Namespace(**ck["args"])
    a.no_cuda = dev.type != "cuda"
    # same sizes as M3NET/train.py for IEMOCAP, --multi_modal --mm_fusion_mthd concat_DHT
    model = Model(a.base_model, 1024, 512, 150, 100, 100, 100, 512, n_speakers=2, max_seq_len=200,
                  window_past=a.windowp, window_future=a.windowf, n_classes=6, listener_state=a.active_listener,
                  context_attention=a.attention, dropout=a.dropout, nodal_attention=a.nodal_attention,
                  no_cuda=a.no_cuda, graph_type=a.graph_type, use_topic=a.use_topic, alpha=a.alpha,
                  multiheads=a.multiheads, graph_construct=a.graph_construct, use_GCN=a.use_gcn,
                  use_residue=a.use_residue, D_m_v=342, D_m_a=1582, modals=a.modals, att_type=a.mm_fusion_mthd,
                  av_using_lstm=a.av_using_lstm, Deep_GCN_nlayers=a.Deep_GCN_nlayers, dataset=a.Dataset,
                  use_speaker=a.use_speaker, use_modal=a.use_modal, norm=a.norm, num_L=a.num_L, num_K=a.num_K)
    model.load_state_dict(ck["model"])
    dialogues = list(_digemo_m3net_dialogues(torch))

    def to_batch(d):
        return {"r": [x.to(dev) for x in d["r"]], "v": d["v"].to(dev), "a": d["a"].to(dev),
                "qmask": d["qmask"].to(dev), "umask": torch.ones(1, d["n"], device=dev),
                "label": d["label"].to(dev), "n": d["n"]}

    batches = [to_batch(d) for d in dialogues]

    def forward(m, b):
        log_prob, *_ = m(b["r"], b["qmask"], b["umask"], [b["n"]], b["a"], b["v"], 0)
        return log_prob.argmax(1), b["label"]

    return model, batches, forward, None, lambda n: to_batch(_long_digemo_m3net(torch, dialogues, n))


def build_digemo(torch, dev):
    sys.path.insert(0, os.path.join(ROOT, "baselines", "digemo"))
    from model import DiGemo

    ck = load_ckpt(torch, os.path.join(WEIGHTS, "digemo", "digemo_iemocap_seed260.pth"))
    args = ck["args"]
    args.no_cuda = dev.type != "cuda"
    model = DiGemo(args, [1024, 342, 1582], 6)   # embedding dims [text, visual, audio] of DiGemo's IEMOCAP features
    sd = ck["model_state_dict"]
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
    dialogues = list(_digemo_m3net_dialogues(torch))

    def to_batch(d):   # DiGemo uses the first RoBERTa layer only
        return {"t": d["r"][0].to(dev), "v": d["v"].to(dev), "a": d["a"].to(dev),
                "qmask": d["qmask"].to(dev), "umask": torch.ones(d["n"], 1, device=dev),
                "label": d["label"].to(dev), "n": d["n"]}

    batches = [to_batch(d) for d in dialogues]

    def forward(m, b):
        fused_logit, *_ = m(b["t"], b["v"], b["a"], b["umask"], b["qmask"], [b["n"]])
        return fused_logit.argmax(-1), b["label"]

    return model, batches, forward, None, lambda n: to_batch(_long_digemo_m3net(torch, dialogues, n))


def build_corect(torch, dev):
    sys.path.insert(0, os.path.join(ROOT, "baselines", "corect"))
    import corect

    ck = load_ckpt(torch, os.path.join(WEIGHTS, "corect", "corect_iemocap_seed260.pth"))
    args = ck["args"]
    args.device = str(dev)
    model = corect.CORECT(args)
    model.load_state_dict(ck["state_dict"])
    test = pickle.load(open(os.path.join(DATA, "corect_iemocap_test.pkl"), "rb"))["test"]

    def make(batch_size):
        args.batch_size = batch_size
        ds = corect.Dataset(test, args)
        return [{k: (v.to(dev) if hasattr(v, "to") else v) for k, v in ds[i].items()} for i in range(len(ds))]

    # CORECT's predictions depend on how dialogues are batched (padding is not masked everywhere): accuracy uses
    # its training batch size (10, as in its own evaluation), timing uses one dialogue per batch like the others
    train_bs = args.batch_size
    acc_batches, batches = make(train_bs), make(1)

    def forward(m, b):
        return m(b), b["label_tensor"]

    def make_long(n):
        parts = _first_n(test, n, lambda s: len(s["labels"]))
        keys = ("text", "audio", "visual", "speakers", "labels", "sentence")   # per-utterance fields (lists / arrays)
        sample = {**test[0], **{k: [x for s, c in parts for x in list(s[k])[:c]] for k in keys if k in test[0]}}
        args.batch_size = 1
        return {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in corect.Dataset([sample], args)[0].items()}

    return model, batches, forward, acc_batches, make_long


BUILDERS = {"dimmer": build_dimmer, "m3net": build_m3net, "corect": build_corect, "digemo": build_digemo}


# --------------------------------------------------------------------------- #
def run_model(name, device, warmup, repeats, energy_min_s=10.0, power_rail="VDD_IN", idle_s=3.0,
              lengths=(), only_lengths=False):
    import torch
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 5:
        torch.backends.cudnn.enabled = False          # cuDNN of older torch builds fails on sm_37 (K80)
    model, batches, forward, acc_batches, make_long = BUILDERS[name](torch, dev)
    model = model.to(dev).eval()
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    scaling = []
    with torch.no_grad():
        # latency vs dialogue length: one dialogue of L utterances, warm-up then median of `repeats` timed passes
        for n in lengths:
            b = make_long(n)
            assert len(forward(model, b)[1]) == n, (name, n)
            with torch.backends.cudnn.flags(enabled=False):
                with torch.profiler.profile(with_flops=True) as prof:
                    forward(model, b)
            gflops = sum(e.flops for e in prof.key_averages() if e.flops) / 1e9
            for _ in range(max(warmup, 10)):   # each new length compiles / caches new kernels: warm up per length
                forward(model, b)
            sync()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            ts = []
            for _ in range(repeats):
                sync(); t0 = time.perf_counter()
                forward(model, b)
                sync(); ts.append((time.perf_counter() - t0) * 1000)
            scaling.append({"utterances": n, "latency_ms": statistics.median(ts),
                            "latency_ms_std": statistics.stdev(ts) if len(ts) > 1 else 0.0,
                            "latency_ms_min": min(ts), "gflops": gflops,
                            "peak_gpu_memory_MB": torch.cuda.max_memory_allocated(dev) / 2 ** 20
                            if dev.type == "cuda" else None})
    if only_lengths:
        return {"model": name, "device": str(dev), "params_M": sum(t.numel() for t in model.parameters()) / 1e6,
                "latency_vs_length": scaling}

    with torch.no_grad():
        # accuracy over the whole test set
        preds, golds = [], []
        for b in acc_batches or batches:
            p, y = forward(model, b)
            preds.append(p.cpu()); golds.append(y.cpu())
        p, y = torch.cat(preds).numpy(), torch.cat(golds).numpy()
        n_utt = len(y)
        per = f1_score(y, p, average=None, labels=list(range(len(LABELS))), zero_division=0)

        # FLOPs per dialogue (matmul / conv, counted by the profiler). cuDNN is off for this pass only: its fused RNN
        # kernels (GRU of M3NET) are not counted, so FLOPs would otherwise depend on the device / backend
        flops = []
        with torch.backends.cudnn.flags(enabled=False):
            for b in batches:
                with torch.profiler.profile(with_flops=True) as prof:
                    forward(model, b)
                flops.append(sum(e.flops for e in prof.key_averages() if e.flops))

        # latency: warm-up, then `repeats` timed passes per dialogue (batch = 1 dialogue)
        for i in range(warmup):
            forward(model, batches[i % len(batches)])
        sync()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        per_dlg = []
        for b in batches:
            ts = []
            for _ in range(repeats):
                sync(); t0 = time.perf_counter()
                forward(model, b)
                sync(); ts.append((time.perf_counter() - t0) * 1000)
            per_dlg.append(statistics.median(ts))
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None

        # energy: idle power first, then whole test-set passes for >= energy_min_s seconds under the power monitor
        energy = None
        mon = PowerMonitor(power_rail) if energy_min_s > 0 else None
        if mon is not None and mon.available:
            sync(); time.sleep(0.5)
            mon.start(); time.sleep(idle_s)
            _, idle_w, _, _ = mon.stop()
            passes, t_end = 0, time.perf_counter() + energy_min_s
            mon.start()
            while passes == 0 or time.perf_counter() < t_end:
                for b in batches:
                    forward(model, b)
                sync(); passes += 1
            e_j, act_w, sec, n_samples = mon.stop()
            dyn_j = max(0.0, e_j - idle_w * sec)
            energy = {"source": mon.source, "rail": mon.rail, "rails_available": mon.all_rails,
                      "idle_W": idle_w, "active_W": act_w, "seconds": sec, "test_set_passes": passes,
                      "samples": n_samples,
                      "J_per_test_set": e_j / passes, "dynamic_J_per_test_set": dyn_j / passes,
                      "mJ_per_dialogue": 1000 * e_j / passes / len(batches),
                      "mJ_per_utterance": 1000 * e_j / passes / n_utt,
                      "dynamic_mJ_per_utterance": 1000 * dyn_j / passes / n_utt}

    total_ms = sum(per_dlg)
    return {
        "model": name, "device": str(dev), "test_dialogues": len(batches), "test_utterances": n_utt,
        "WA": 100 * accuracy_score(y, p), "UA": 100 * balanced_accuracy_score(y, p),
        "WF1": 100 * f1_score(y, p, average="weighted"),
        "per_class_f1": {c: round(100 * float(v), 2) for c, v in zip(LABELS, per)},
        "params_M": sum(t.numel() for t in model.parameters()) / 1e6,
        "gflops_per_dialogue": float(np.mean(flops)) / 1e9, "gflops_test_set": float(np.sum(flops)) / 1e9,
        "latency_ms_per_dialogue_mean": statistics.mean(per_dlg), "latency_ms_per_dialogue_std": statistics.stdev(per_dlg),
        "latency_ms_per_utterance": total_ms / n_utt, "throughput_utt_per_s": 1000 * n_utt / total_ms,
        "test_set_time_s": total_ms / 1000, "peak_gpu_memory_MB": peak, "energy": energy,
        "latency_vs_length": scaling,
    }


def device_info(device):
    import torch

    info = {"host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__}
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    for cmd, key in ((["nvpmodel", "-q"], "nvpmodel"), (["cat", "/etc/nv_tegra_release"], "l4t")):
        try:
            info[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated subset of " + ",".join(MODELS))
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--warmup", type=int, default=20, help="untimed forward passes before timing")
    ap.add_argument("--repeats", type=int, default=10, help="timed passes per dialogue (median is kept)")
    ap.add_argument("--energy_min_s", type=float, default=10.0,
                    help="seconds of repeated test-set passes for the energy measurement (0 = no energy)")
    ap.add_argument("--power_rail", default="VDD_IN",
                    help="Jetson INA3221 rail used for energy (VDD_IN = module input; e.g. VDD_CPU_GPU_CV)")
    ap.add_argument("--idle_s", type=float, default=3.0, help="seconds of idle power measured before")
    ap.add_argument("--lengths", default="",
                    help="latency vs dialogue length, e.g. 10,20,50,100,150,200 utterances per dialogue")
    ap.add_argument("--only_lengths", action="store_true",
                    help="only the --lengths measurement (skip accuracy, FLOPs on the test set, energy)")
    ap.add_argument("--out", default=None, help="write all results to this JSON file")
    ap.add_argument("--_worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args._worker:   # child process: one model, result as the last stdout line
        lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
        print("RESULT " + json.dumps(run_model(args._worker, args.device, args.warmup, args.repeats,
                                               args.energy_min_s, args.power_rail, args.idle_s,
                                               lengths, args.only_lengths)), flush=True)
        return

    results = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        assert name in MODELS, name
        print(f"[{name}] running ...", flush=True)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--_worker", name, "--device", args.device,
                            "--warmup", str(args.warmup), "--repeats", str(args.repeats),
                            "--energy_min_s", str(args.energy_min_s), "--power_rail", args.power_rail,
                            "--idle_s", str(args.idle_s), "--lengths", args.lengths]
                           + (["--only_lengths"] if args.only_lengths else []),
                           capture_output=True, text=True)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
        if r.returncode or not line:
            print(f"[{name}] FAILED\n{r.stderr[-3000:]}", flush=True)
            continue
        results.append(json.loads(line[-1][7:]))

    info = device_info(args.device)
    print(f"\ndevice: {info.get('gpu', args.device)} | torch {info['torch']} | {info['machine']}")
    full = [r for r in results if "WA" in r]
    if full:
        print(f"{'model':8s} {'WA':>6s} {'UA':>6s} {'WF1':>6s} | {'params(M)':>9s} {'GFLOPs/dlg':>10s} "
              f"{'ms/dlg':>14s} {'ms/utt':>7s} {'utt/s':>8s} {'peak MB':>8s} | {'J/test':>7s} {'mJ/utt':>7s} "
              f"{'dyn mJ/utt':>10s} {'W':>6s}")
    for r in full:
        mem = f"{r['peak_gpu_memory_MB']:8.1f}" if r["peak_gpu_memory_MB"] is not None else f"{'-':>8s}"
        print(f"{r['model']:8s} {r['WA']:6.2f} {r['UA']:6.2f} {r['WF1']:6.2f} | {r['params_M']:9.2f} "
              f"{r['gflops_per_dialogue']:10.3f} {r['latency_ms_per_dialogue_mean']:7.2f} ± "
              f"{r['latency_ms_per_dialogue_std']:5.2f} {r['latency_ms_per_utterance']:7.3f} "
              f"{r['throughput_utt_per_s']:8.1f} {mem} | " + (
                  f"{r['energy']['J_per_test_set']:7.3f} {r['energy']['mJ_per_utterance']:7.3f} "
                  f"{r['energy']['dynamic_mJ_per_utterance']:10.3f} {r['energy']['active_W']:6.2f}"
                  if r.get("energy") else f"{'-':>7s} {'-':>7s} {'-':>10s} {'-':>6s}"))
    if full:
        e = next((r["energy"] for r in full if r.get("energy")), None)
        print(f"energy: {e['source']} rail {e['rail']} (available: {', '.join(e['rails_available'])}), "
              f"idle {e['idle_W']:.2f} W" if e else "energy: no power sensor found (Jetson INA3221 or NVML)")
    scal = [r for r in results if r.get("latency_vs_length")]
    if scal:
        ns = [x["utterances"] for x in scal[0]["latency_vs_length"]]
        print("\nlatency (ms, median, batch = 1 dialogue) vs utterances per dialogue")
        print(f"{'model':8s} " + " ".join(f"{n:>8d}" for n in ns))
        for r in scal:
            print(f"{r['model']:8s} " + " ".join(f"{x['latency_ms']:8.2f}" for x in r["latency_vs_length"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump({"device_info": info, "results": results}, open(args.out, "w"), indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
