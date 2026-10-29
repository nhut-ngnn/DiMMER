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


class DialogueDataset(Dataset):
    def __init__(self, data: dict, ids: list):
        self.d = data["dialogues"]
        self.ids = list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = self.d[self.ids[i]]
        return {
            "t": torch.as_tensor(np.asarray(x["text"]), dtype=torch.float32),
            "a": torch.as_tensor(np.asarray(x["audio"]), dtype=torch.float32),
            "v": torch.as_tensor(np.asarray(x["visual"]), dtype=torch.float32),
            "speakers": torch.as_tensor(x["speakers"], dtype=torch.long),
            "labels": torch.as_tensor(x["labels"], dtype=torch.long),
        }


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
    return out
