"""End-to-end image + context model for the iNaturalist disease dataset.

Branches (each can be switched off for ablations):
    image      timm backbone -> pooled embedding -> projection
    weather    bidirectional GRU over the 28-day daily weather sequence
    knowledge  MLP over epidemiological indices / window summaries
    where_when MLP over location (3-D unit vector + elevation) and season (day-of-year)
Fusion:
    "concat"  concatenate branch embeddings -> MLP head
    "gated"   each context branch is scaled by a learned gate in [0, 1] computed from
              *measured* reliability signals (GPS uncertainty, missing weather, photo blur /
              brightness / contrast) and the image embedding, then concatenated
Modality dropout randomly zeroes whole context branches during training so the model
cannot depend on any single input and degrades gracefully when one is missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset

from lib.context import ContextFeatures

CONTEXT_BRANCHES = ("weather", "knowledge", "where_when")
RELIABILITY_NAMES = ["log_coord_uncertainty_km", "coord_uncertainty_unknown", "weather_nan_frac",
                     "blur", "brightness", "contrast"]


def image_quality(rgb: np.ndarray) -> list[float]:
    """Measured photo quality in [0, 1]: sharpness (Laplacian variance), exposure, contrast."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = float(np.clip(cv2.Laplacian(gray, cv2.CV_32F).var() / 500.0, 0, 1))
    brightness = float(1.0 - abs(gray.mean() - 127.5) / 127.5)
    contrast = float(np.clip(gray.std() / 64.0, 0, 1))
    return [blur, brightness, contrast]


class Standardizer:
    def __init__(self, x: np.ndarray):
        flat = x.reshape(-1, x.shape[-1])
        self.mean = np.nanmean(flat, 0)
        self.std = np.nanstd(flat, 0) + 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num((x - self.mean) / self.std).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class INatMultimodalDataset(Dataset):
    """One item per observation. Training picks a random photo of the observation;
    evaluation always uses the first photo."""

    def __init__(self, gbif_ids, ctx: ContextFeatures, photos: pd.DataFrame, image_root: Path,
                 transform, train: bool, standardizers: dict):
        self.ids = list(gbif_ids)
        self.train = train
        self.transform = transform
        self.image_root = Path(image_root)
        self.photos = photos[photos["gbif_id"].isin(self.ids)].groupby("gbif_id")["image_path"].apply(list).to_dict()
        obs = ctx.obs.loc[self.ids]
        self.labels = obs["label"].to_numpy()
        self.weather = standardizers["weather"](np.stack(ctx.daily.loc[self.ids].to_list()))
        self.knowledge = standardizers["knowledge"](ctx.knowledge(self.ids))
        self.where_when = standardizers["where_when"](ctx.build(self.ids, ("where", "when")))
        unc = obs["coord_uncertainty_m"].to_numpy(dtype=float)
        self.meta_reliability = np.stack([
            np.log1p(np.nan_to_num(unc, nan=0.0) / 1000.0),
            np.isnan(unc).astype(float),
            ctx.summary.loc[self.ids, "weather_nan_frac"].to_numpy(),
        ], 1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        paths = self.photos[self.ids[i]]
        path = paths[np.random.randint(len(paths))] if self.train else paths[0]
        with Image.open(self.image_root / path) as img:
            rgb = np.array(img.convert("RGB"))
        reliability = np.concatenate([self.meta_reliability[i], image_quality(rgb)]).astype(np.float32)
        return {
            "image": self.transform(image=rgb)["image"],
            "weather": torch.from_numpy(self.weather[i]),
            "knowledge": torch.from_numpy(self.knowledge[i]),
            "where_when": torch.from_numpy(self.where_when[i]),
            "reliability": torch.from_numpy(reliability),
            "label": torch.tensor(int(self.labels[i])),
            "gbif_id": torch.tensor(int(self.ids[i])),
        }


def mlp(in_dim: int, out_dim: int, hidden: int = 128, dropout: float = 0.2) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim))


class MultimodalNet(nn.Module):
    def __init__(self, num_classes: int, backbone: str, branches: tuple[str, ...], fusion: str,
                 weather_dim: int, knowledge_dim: int, where_when_dim: int, embed_dim: int = 256,
                 modality_dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        self.branches, self.fusion, self.modality_dropout = branches, fusion, modality_dropout
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.image_proj = nn.Sequential(nn.Linear(self.backbone.num_features, embed_dim), nn.LayerNorm(embed_dim))
        self.encoders = nn.ModuleDict()
        if "weather" in branches:
            self.weather_gru = nn.GRU(weather_dim, embed_dim // 2, num_layers=2, batch_first=True,
                                      bidirectional=True, dropout=0.2)
            self.encoders["weather"] = nn.LayerNorm(embed_dim)
        if "knowledge" in branches:
            self.encoders["knowledge"] = mlp(knowledge_dim, embed_dim)
        if "where_when" in branches:
            self.encoders["where_when"] = mlp(where_when_dim, embed_dim)
        if fusion == "gated" and branches:
            self.gate = nn.Sequential(nn.Linear(embed_dim + len(RELIABILITY_NAMES), 64), nn.GELU(),
                                      nn.Linear(64, len(branches)), nn.Sigmoid())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim * (1 + len(branches)), embed_dim),
                                  nn.GELU(), nn.Dropout(0.2), nn.Linear(embed_dim, num_classes))

    def encode_context(self, batch: dict) -> dict[str, torch.Tensor]:
        out = {}
        if "weather" in self.branches:
            seq, _ = self.weather_gru(batch["weather"])
            out["weather"] = self.encoders["weather"](seq.mean(1))
        for name in ("knowledge", "where_when"):
            if name in self.branches:
                out[name] = self.encoders[name](batch[name])
        return out

    def forward(self, batch: dict, drop: tuple[str, ...] = ()) -> tuple[torch.Tensor, torch.Tensor | None]:
        img = self.image_proj(self.backbone(batch["image"]))
        ctx = self.encode_context(batch)
        gates = None
        if self.fusion == "gated" and self.branches:
            gates = self.gate(torch.cat([img.detach(), batch["reliability"]], 1))
        parts = [img]
        for k, name in enumerate(self.branches):
            e = ctx[name]
            if gates is not None:
                e = e * gates[:, k:k + 1]
            if name in drop:
                e = torch.zeros_like(e)
            elif self.training and self.modality_dropout > 0:
                keep = (torch.rand(e.size(0), 1, device=e.device) > self.modality_dropout).float()
                e = e * keep
            parts.append(e)
        return self.head(torch.cat(parts, 1)), gates


def load_stage1_backbone(model: MultimodalNet, ckpt_path: Path) -> None:
    """Initialise the image backbone from a stage-1 image-only checkpoint (classifier dropped)."""
    state = torch.load(ckpt_path, map_location="cpu")["model"]
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    missing, unexpected = model.backbone.load_state_dict(state, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2))
