"""Dialogue-level dataset over pre-extracted utterance features.

Expected pickle (written by scripts/extract_features.py):
{
  "dialogues": {dialogue_id: {"text": np.ndarray (N, d_t), "audio": (N, d_a), "visual": (N, d_v),
                              "speakers": [int]*N, "labels": [int]*N, "utt_ids": [str]*N}},
  "splits": {"train": [ids], "valid": [ids], "test": [ids]},
  "label_names": [...], "speaker_vocab": {name: id}, "dims": {"text": d_t, "audio": d_a, "visual": d_v}
}
"""
from __future__ import annotations

import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset

KEYS = {"t": "text", "a": "audio", "v": "visual"}


def load_features(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def split_ids(data: dict, valid_ratio: float = 0.1, seed: int = 0):
    """Use the 'valid' split of the features if any; otherwise carve one out of train (MMGCN protocol)."""
    sp = data["splits"]
    train, valid, test = list(sp["train"]), list(sp.get("valid", [])), list(sp["test"])
    if not valid and valid_ratio > 0:
        rng = random.Random(seed)
        rng.shuffle(train)
        k = int(round(len(train) * valid_ratio))
        valid, train = train[:k], train[k:]
    return train, valid, test


def session_of(dialogue_id: str) -> int:
    return int(dialogue_id[3:5])  # 'Ses05F_impro01' -> 5


def loso_ids(dialogue_ids, test_session: int = 5, valid_ratio: float = 0.1, seed: int = 0):
    """IEMOCAP leave-one-session-out: test = `test_session` (used for testing only), train = the other
    sessions, minus `valid_ratio` of their dialogues moved to valid (same draw as split_ids).

    The session is read from the dialogue id, so the train/valid/test split stored in the features is ignored.
    """
    ids = sorted(dialogue_ids)
    if not all(d.startswith("Ses") for d in ids):
        raise ValueError("LOSO needs IEMOCAP dialogue ids ('Ses01F_impro01', ...)")
    test = [d for d in ids if session_of(d) == test_session]
    if not test:
        raise ValueError(f"no dialogue of session {test_session}")
    train = [d for d in ids if session_of(d) != test_session]
    return split_ids({"splits": {"train": train, "test": test}}, valid_ratio, seed)


class DialogueDataset(Dataset):
    """crop > 0 (training only): with probability `crop` a dialogue is replaced by a random contiguous sub-dialogue
    of length ~ U[ceil(crop_min * n), n] (sub-dialogue augmentation: more, shorter contexts from few dialogues)."""

    def __init__(self, data: dict, ids: list, crop: float = 0.0, crop_min: float = 0.5):
        self.d = data["dialogues"]
        self.ids = list(ids)
        self.crop, self.crop_min = crop, crop_min

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = self.d[self.ids[i]]
        aux = {}
        if "vad" in x:   # IEMOCAP dimensional labels (N, 3), NaN = missing (scripts/add_aux_labels.py)
            aux["vad"] = torch.as_tensor(np.asarray(x["vad"]), dtype=torch.float32)
        if "sent" in x:  # MELD sentiment (N,), -1 = missing
            aux["sent"] = torch.as_tensor(np.asarray(x["sent"]), dtype=torch.long)
        if "soft" in x:  # ensemble-distillation targets (N, C), NaN = none (scripts/train.py --distill)
            aux["soft"] = torch.as_tensor(np.asarray(x["soft"]), dtype=torch.float32)
        out = {**aux,
            "t": torch.as_tensor(np.asarray(x["text"]), dtype=torch.float32),
            "a": torch.as_tensor(np.asarray(x["audio"]), dtype=torch.float32),
            "v": torch.as_tensor(np.asarray(x["visual"]), dtype=torch.float32),
            "speakers": torch.as_tensor(x["speakers"], dtype=torch.long),
            "labels": torch.as_tensor(x["labels"], dtype=torch.long),
        }
        n = out["labels"].numel()
        if self.crop > 0 and n > 2 and random.random() < self.crop:
            k = random.randint(max(2, int(np.ceil(self.crop_min * n))), n)
            s0 = random.randint(0, n - k)
            out = {key: v[s0:s0 + k] for key, v in out.items()}
        return out


def collate(batch):
    L = max(b["labels"].numel() for b in batch)
    B = len(batch)
    out = {}
    for m in ("t", "a", "v"):
        d = batch[0][m].shape[-1]
        x = torch.zeros(B, L, d)
        for i, b in enumerate(batch):
            x[i, : b[m].shape[0]] = b[m]
        out[m] = x
    out["speakers"] = torch.zeros(B, L, dtype=torch.long)
    out["labels"] = torch.full((B, L), -1, dtype=torch.long)
    out["mask"] = torch.zeros(B, L, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["labels"].numel()
        out["speakers"][i, :n] = b["speakers"]
        out["labels"][i, :n] = b["labels"]
        out["mask"][i, :n] = True
    if "vad" in batch[0]:
        out["vad"] = torch.full((B, L, 3), float("nan"))
        for i, b in enumerate(batch):
            out["vad"][i, : b["vad"].shape[0]] = b["vad"]
    if all("soft" in b for b in batch):
        C = batch[0]["soft"].shape[-1]
        out["soft"] = torch.full((B, L, C), float("nan"))
        for i, b in enumerate(batch):
            out["soft"][i, : b["soft"].shape[0]] = b["soft"]
    if "sent" in batch[0]:
        out["sent"] = torch.full((B, L), -1, dtype=torch.long)
        for i, b in enumerate(batch):
            out["sent"][i, : b["sent"].shape[0]] = b["sent"]
    return out
