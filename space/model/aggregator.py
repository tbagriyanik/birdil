"""Learned aggregation of per-chunk predictions for long inputs.

The base LM only sees ``max_len`` characters at a time, so long texts are split
into chunks. Instead of averaging chunk probabilities by character count — which
dilutes the chunk that actually carries the question — a small MLP learns which
chunks matter (usually the last ones) and how to combine them.

The aggregator is trained offline by ``train_aggregator.py`` on synthetic long
texts built from ``TRAIN_DATA`` and stored next to the model as
``aggregator.pt``. When the file is missing, ``predict_text`` falls back to the
character-weighted average.
"""

import os

import torch
import torch.nn as nn

NUM_SLOTS = 8
NUM_CLASSES = 3
HIDDEN = 48


class ChunkAggregator(nn.Module):
    """Small MLP over a fixed-width vector of per-chunk statistics."""

    def __init__(self, num_slots: int = NUM_SLOTS, num_classes: int = NUM_CLASSES,
                 hidden: int = HIDDEN):
        super().__init__()
        self.num_slots = num_slots
        self.num_classes = num_classes
        in_dim = num_slots * (num_classes + 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)

    @torch.no_grad()
    def combine(self, chunk_infos, device="cpu", temperature=1.0):
        """chunk_infos: list of (probs, weight); returns a probability list."""
        features = build_aggregation_features(chunk_infos, self.num_slots,
                                              self.num_classes)
        logits = self.forward(features.unsqueeze(0).to(device))
        probs = torch.softmax(
            logits / max(float(temperature or 1.0), 1e-3), dim=-1)[0].tolist()
        return probs

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "num_slots": self.num_slots,
            "num_classes": self.num_classes,
            "hidden": self.net[0].out_features,
            "state": self.state_dict(),
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "ChunkAggregator":
        try:
            data = torch.load(path, map_location=device, weights_only=True)
        except TypeError:  # compatibility with older PyTorch versions
            data = torch.load(path, map_location=device)
        model = cls(num_slots=data.get("num_slots", NUM_SLOTS),
                    num_classes=data.get("num_classes", NUM_CLASSES),
                    hidden=data.get("hidden", HIDDEN))
        model.load_state_dict(data["state"])
        model.to(device)
        model.eval()
        return model


def build_aggregation_features(chunk_infos, num_slots: int = NUM_SLOTS,
                               num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Flatten per-chunk (probs, weight) pairs into a fixed-width feature vector.

    Each slot carries the chunk's class probabilities, a presence flag and a
    length fraction. Overflow chunks beyond ``num_slots`` are merged into the
    last slot so the question-bearing tail is never dropped.
    """
    infos = list(chunk_infos)
    if len(infos) > num_slots:
        head, tail = infos[: num_slots - 1], infos[num_slots - 1 :]
        total = sum(weight for _, weight in tail) or 1.0
        merged_probs = [
            sum(probs[c] * weight for probs, weight in tail) / total
            for c in range(num_classes)
        ]
        merged_weight = sum(weight for _, weight in tail)
        infos = head + [(merged_probs, merged_weight)]

    max_weight = max((weight for _, weight in infos), default=1.0) or 1.0
    features = []
    for i in range(num_slots):
        if i < len(infos):
            probs, weight = infos[i]
            features.extend(float(p) for p in probs[:num_classes])
            features.append(1.0)
            features.append(float(weight) / max_weight)
        else:
            features.extend([0.0] * num_classes)
            features.extend([0.0, 0.0])
    return torch.tensor(features, dtype=torch.float32)
