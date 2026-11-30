"""Frozen utterance-level encoders (the 'Feature Extraction' stage of Fig. 1, with the
paper's RoBERTa / openSMILE / DenseNet replaced by BERT / Wav2Vec2.0 / CLIP).

Each encoder maps ONE utterance to ONE vector:
  text   : BERT            -> [CLS] or masked-mean of the chosen layer(s)       (768)
  audio  : Wav2Vec2.0      -> time-mean of the chosen transformer layer(s)      (768 base / 1024 large)
  visual : CLIP image tower-> projected image embedding (512 for ViT-B/32) or, with embed='pooled', the
                              pooled output before the projection (1024 for ViT-L/14), averaged over K frames
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


def _freeze(m: nn.Module):
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _select_layers(hidden_states, layers: Sequence[int]):
    """Average the requested hidden-state layers (index into the HF tuple; -1 = last)."""
    return torch.stack([hidden_states[i] for i in layers], 0).mean(0)


class BertTextEncoder(nn.Module):
    def __init__(self, name: str = "bert-base-uncased", pooling: str = "cls",
                 layers: Sequence[int] = (-1,), max_length: int = 128,
                 model=None, tokenizer=None, freeze: bool = True):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tok = tokenizer or AutoTokenizer.from_pretrained(name)
        self.model = model or AutoModel.from_pretrained(name)
        self.pooling, self.layers, self.max_length = pooling, tuple(layers), max_length
        self.frozen = freeze
        if freeze:
            _freeze(self.model)

    @property
    def dim(self):
        return self.model.config.hidden_size

    def forward(self, texts: list[str]) -> torch.Tensor:
        dev = next(self.model.parameters()).device
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_length,
                       return_tensors="pt").to(dev)
        with torch.set_grad_enabled(not self.frozen):
            out = self.model(**enc, output_hidden_states=True)
            h = _select_layers(out.hidden_states, self.layers)
            if self.pooling == "cls":
                return h[:, 0]
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)


class Wav2Vec2AudioEncoder(nn.Module):
    """Utterances are encoded one by one: wav2vec2-base uses group-norm and was trained
    without attention masks, so zero-padding in a batch would change the features."""

    def __init__(self, name: str = "facebook/wav2vec2-base", layers: Sequence[int] = (-1,),
                 sample_rate: int = 16000, max_seconds: float = 20.0,
                 model=None, feature_extractor=None, freeze: bool = True):
        super().__init__()
        from transformers import AutoFeatureExtractor, AutoModel

        self.fe = feature_extractor or AutoFeatureExtractor.from_pretrained(name)
        self.model = model or AutoModel.from_pretrained(name)   # wav2vec2 / HuBERT / WavLM
        self.layers, self.sr, self.max_len = tuple(layers), sample_rate, int(max_seconds * sample_rate)
        self.frozen = freeze
        if freeze:
            _freeze(self.model)

    @property
    def dim(self):
        return self.model.config.hidden_size

    def forward(self, waves: list[np.ndarray]) -> torch.Tensor:
        dev = next(self.model.parameters()).device
        feats = []
        for w in waves:
            w = np.asarray(w, dtype=np.float32)[: self.max_len]
            if w.size < self.sr // 10:  # pad very short clips to 100 ms
                w = np.pad(w, (0, self.sr // 10 - w.size))
            x = self.fe(w, sampling_rate=self.sr, return_tensors="pt").input_values.to(dev)
            with torch.set_grad_enabled(not self.frozen):
                out = self.model(x, output_hidden_states=True)
                feats.append(_select_layers(out.hidden_states, self.layers).mean(1).squeeze(0))
        return torch.stack(feats, 0)


class ClipVisualEncoder(nn.Module):
    def __init__(self, name: str = "openai/clip-vit-base-patch32", normalize: bool = True,
                 embed: str = "proj", model=None, processor=None, freeze: bool = True):
        """embed: 'proj' -> image_embeds (projection_dim), 'pooled' -> pooled output (hidden_size)."""
        super().__init__()
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        assert embed in ("proj", "pooled"), embed
        self.proc = processor or CLIPImageProcessor.from_pretrained(name)
        self.model = model or CLIPVisionModelWithProjection.from_pretrained(name)
        self.normalize, self.embed = normalize, embed
        self.frozen = freeze
        if freeze:
            _freeze(self.model)

    @property
    def dim(self):
        cfg = self.model.config
        return cfg.projection_dim if self.embed == "proj" else cfg.hidden_size

    def forward(self, frame_lists: list[list]) -> torch.Tensor:
        """frame_lists: per utterance, a list of PIL images / HxWx3 uint8 arrays (face crops
        recommended). Utterances with no frames get a zero vector."""
        dev = next(self.model.parameters()).device
        out = []
        for frames in frame_lists:
            if len(frames) == 0:
                out.append(torch.zeros(self.dim, device=dev))
                continue
            px = self.proc(images=list(frames), return_tensors="pt").pixel_values.to(dev)
            with torch.set_grad_enabled(not self.frozen):
                if self.embed == "proj":
                    e = self.model(pixel_values=px).image_embeds              # (K, projection_dim)
                else:
                    e = self.model.vision_model(pixel_values=px).pooler_output  # (K, hidden_size)
                if self.normalize:
                    e = torch.nn.functional.normalize(e, dim=-1)
                out.append(e.mean(0))
        return torch.stack(out, 0)
