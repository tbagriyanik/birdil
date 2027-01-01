"""Small Transformer-based language model for yes/no/unsure question answering.

Character-level tokenizer + Transformer encoder + mean pooling + linear head.
Self-contained: no external tokenizer or pretrained weights required.
"""

import json
import math
import os
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharTokenizer:
    """Character-level tokenizer with a small fixed vocabulary."""

    def __init__(self, vocab: List[str] = None, max_len: int = 64):
        self.pad_token = "<pad>"
        self.unk_token = "UNK"
        self.cls_token = "<cls>"
        self.sep_token = "<sep>"
        self.max_len = max_len

        if vocab is None:
            vocab = [
                self.pad_token, self.unk_token, self.cls_token, self.sep_token,
            ]
            # Turkish + English letters, digits, punctuation and space
            chars = (
                "abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "çğıöşüÇĞİÖŞÜ"
                "0123456789"
                " .,!?;:'\"()-–—+=*/%@$&_#"
            )
            vocab += list(chars)
        self.vocab = list(dict.fromkeys(vocab))  # preserve order, drop dupes
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for i, ch in enumerate(self.vocab)}
        self.pad_id = self.stoi[self.pad_token]
        self.unk_id = self.stoi[self.unk_token]
        self.cls_id = self.stoi[self.cls_token]
        self.sep_id = self.stoi[self.sep_token]

    def __len__(self):
        return len(self.vocab)

    def encode(self, text: str) -> List[int]:
        ids = [self.cls_id]
        for ch in text[: self.max_len - 2]:
            ids.append(self.stoi.get(ch, self.unk_id))
        ids.append(self.sep_id)
        if len(ids) < self.max_len:
            ids += [self.pad_id] * (self.max_len - len(ids))
        return ids[: self.max_len]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos.get(i, self.unk_token) for i in ids
                       if i not in (self.pad_id, self.cls_id, self.sep_id))

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "max_len": self.max_len}, f,
                      ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(vocab=data["vocab"], max_len=data.get("max_len", 64))


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding with a safety fallback for longer inputs."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model, çift sayı olmalı (sinüs pozisyon kodu için).")
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len <= self.max_len:
            return x + self.pe[:, :seq_len]
        # Never silently drop positions: recompute for the extra tail.
        positions = torch.arange(self.max_len, seq_len,
                                dtype=self.pe.dtype, device=x.device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.pe.shape[-1], 2, dtype=torch.float)
                             * (-math.log(10000.0) / self.pe.shape[-1]))
        extra = torch.zeros(seq_len - self.max_len, self.pe.shape[-1])
        extra[:, 0::2] = torch.sin(positions * div_term)
        extra[:, 1::2] = torch.cos(positions * div_term)
        pe = torch.cat([self.pe, extra.to(self.pe.dtype)], dim=0)
        return x + pe.unsqueeze(0)[:, :seq_len]


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder layer.

    Pre-layer normalization plus a residual connection around the head makes
    deeper stacks trainable without warmup, and the extra LayerNorm before the
    classifier stabilizes the pooled representation.
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int,
                 dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                               batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        act = {"gelu": nn.GELU, "relu": nn.ReLU}[activation]
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout1 = nn.Dropout(dropout)
        self.act = act()
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                src_key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, attn_mask=None,
                                     key_padding_mask=src_key_padding_mask)
        x = x + self.dropout1(attn_out)
        h = self.norm2(x)
        x = x + self.dropout2(self.linear2(self.act(self.linear1(h))))
        return x


class SmallLM(nn.Module):
    """Compact Transformer encoder classifier.

    Input: token id tensor of shape (batch, seq_len)
    Output: logits of shape (batch, num_classes)

    The head concatenates the <cls> token vector with mask-aware mean pooling,
    which is noticeably more discriminative than mean pooling alone.
    """

    def __init__(self, vocab_size: int, num_classes: int = 3,
                 d_model: int = 128, nhead: int = 8, num_layers: int = 4,
                 dim_feedforward: int = 256, max_len: int = 64,
                 dropout: float = 0.1, pooling: str = "cls+mean",
                 activation: str = "gelu"):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model, nhead'e tam bölünmeli.")
        if pooling not in ("cls", "mean", "cls+mean"):
            raise ValueError("pooling 'cls', 'mean' veya 'cls+mean' olmalı.")
        self.d_model = d_model
        self.num_classes = num_classes
        self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, nhead, dim_feedforward, dropout, activation)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.activation_name = activation
        self.dropout = nn.Dropout(dropout)
        head_dim = d_model * len(pooling.split("+"))
        self.classifier = nn.Sequential(
            nn.Linear(head_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )
        self._init_weights()
        # Fitted post-training via model/calibration.py; 1.0 = unscaled.
        self.temperature = 1.0

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.embedding_dropout(x)
        # Transformer expects True = positions to ignore
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = attention_mask == 0
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)
        x = self.final_norm(x)

        if attention_mask is None:
            mask = torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
        else:
            mask = attention_mask.to(x.dtype)
        mask = mask.unsqueeze(-1)
        valid = mask.sum(dim=1).clamp(min=1)

        parts = []
        if "cls" in self.pooling:
            parts.append(x[:, 0])
        if "mean" in self.pooling:
            parts.append((x * mask).sum(dim=1) / valid)
        x = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

        x = self.dropout(x)
        return self.classifier(x)

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor = None):
        logits = self.forward(input_ids, attention_mask)
        temperature = getattr(self, "temperature", 1.0) or 1.0
        probs = F.softmax(logits / max(float(temperature), 1e-3), dim=-1)
        pred = probs.argmax(dim=-1)
        return pred, probs


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_attention_mask(input_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    return (input_ids != pad_id).long()


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve auto/cpu/cuda safely, with a clear CPU fallback."""
    requested = (requested or "auto").lower().strip()
    if requested == "gpu":
        requested = "cuda"
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA istendi ancak kullanılabilir bir GPU bulunamadı.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("device yalnızca 'auto', 'cpu' veya 'cuda' olabilir.")


def save_model(model: SmallLM, tokenizer: CharTokenizer, label_names: dict,
               dir_path: str):
    os.makedirs(dir_path, exist_ok=True)
    torch.save({"model_state": model.state_dict(),
                "arch": "pre-norm+cls-mean"},
               os.path.join(dir_path, "model.pt"))
    tokenizer.save(os.path.join(dir_path, "tokenizer.json"))
    with open(os.path.join(dir_path, "label_names.json"), "w",
              encoding="utf-8") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)
    config = {
        "vocab_size": len(tokenizer),
        "num_classes": len(label_names),
        "d_model": model.d_model,
        "max_len": tokenizer.max_len,
        "nhead": model.layers[0].self_attn.num_heads,
        "num_layers": len(model.layers),
        "dim_feedforward": model.layers[0].linear1.out_features,
        "dropout": model.dropout.p,
        "pooling": model.pooling,
        "activation": model.activation_name,
        "num_params": count_parameters(model),
    }
    with open(os.path.join(dir_path, "config.json"), "w",
              encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def load_model(dir_path: str, device: str = "cpu") -> tuple:
    with open(os.path.join(dir_path, "config.json"), "r",
              encoding="utf-8") as f:
        config = json.load(f)
    with open(os.path.join(dir_path, "label_names.json"), "r",
              encoding="utf-8") as f:
        label_names_raw = json.load(f)
    label_names = {int(k): v for k, v in label_names_raw.items()}
    tokenizer = CharTokenizer.load(os.path.join(dir_path, "tokenizer.json"))
    model = SmallLM(
        vocab_size=config["vocab_size"],
        num_classes=config["num_classes"],
        d_model=config.get("d_model", 64),
        nhead=config.get("nhead", 4),
        num_layers=config.get("num_layers", 3),
        dim_feedforward=config.get("dim_feedforward", 256),
        max_len=config.get("max_len", 64),
        dropout=config.get("dropout", 0.1),
        pooling=config.get("pooling", "cls+mean"),
        activation=config.get("activation", "gelu"),
    )
    model_path = os.path.join(dir_path, "model.pt")
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:  # compatibility with older PyTorch versions
        state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    calibration_path = os.path.join(dir_path, "calibration.json")
    if os.path.isfile(calibration_path):
        try:
            with open(calibration_path, "r", encoding="utf-8") as f:
                calibration = json.load(f)
            temperature = float(calibration.get("temperature", 1.0))
            if temperature > 0:
                model.temperature = temperature
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    model._aggregator = None
    aggregator_path = os.path.join(dir_path, "aggregator.pt")
    if os.path.isfile(aggregator_path):
        try:
            from model.aggregator import ChunkAggregator
            model._aggregator = ChunkAggregator.load(aggregator_path,
                                                     device=device)
        except Exception:
            model._aggregator = None
    return model, tokenizer, label_names


if __name__ == "__main__":
    tok = CharTokenizer()
    print("Vocab size:", len(tok))
    ids = tok.encode("Hava güzel mi?")
    print("Encoded:", ids)
    print("Decoded:", tok.decode(ids))
    model = SmallLM(vocab_size=len(tok))
    params = sum(p.numel() for p in model.parameters())
    print("Params:", params)
    dummy = torch.tensor([ids])
    mask = build_attention_mask(dummy, tok.pad_id)
    logits = model(dummy, mask)
    print("Logits shape:", logits.shape)
