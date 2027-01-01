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
                " .,!?;:'\"()-–—"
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
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class SmallLM(nn.Module):
    """Tiny Transformer encoder classifier.

    Input: token id tensor of shape (batch, seq_len)
    Output: logits of shape (batch, num_classes)
    """

    def __init__(self, vocab_size: int, num_classes: int = 3,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 3,
                 dim_feedforward: int = 128, max_len: int = 64,
                 dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        # Transformer expects True = positions to ignore
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = attention_mask == 0
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        # Mean pool over non-pad tokens
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor = None):
        logits = self.forward(input_ids, attention_mask)
        probs = F.softmax(logits, dim=-1)
        pred = probs.argmax(dim=-1)
        return pred, probs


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
    torch.save(model.state_dict(), os.path.join(dir_path, "model.pt"))
    tokenizer.save(os.path.join(dir_path, "tokenizer.json"))
    with open(os.path.join(dir_path, "label_names.json"), "w",
              encoding="utf-8") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)
    config = {
        "vocab_size": len(tokenizer),
        "num_classes": len(label_names),
        "d_model": model.d_model,
        "max_len": tokenizer.max_len,
        "nhead": model.encoder.layers[0].self_attn.num_heads,
        "num_layers": len(model.encoder.layers),
        "dim_feedforward": model.encoder.layers[0].linear1.out_features,
        "dropout": model.dropout.p,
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
        dim_feedforward=config.get("dim_feedforward", 128),
        max_len=config.get("max_len", 64),
        dropout=config.get("dropout", 0.1),
    )
    model_path = os.path.join(dir_path, "model.pt")
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:  # compatibility with older PyTorch versions
        state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, tokenizer, label_names


if __name__ == "__main__":
    tok = CharTokenizer()
    print("Vocab size:", len(tok))
    ids = tok.encode("Hava güzel mi?")
    print("Encoded:", ids)
    print("Decoded:", tok.decode(ids))
    model = SmallLM(vocab_size=len(tok))
    dummy = torch.tensor([ids])
    mask = build_attention_mask(dummy, tok.pad_id)
    logits = model(dummy, mask)
    print("Logits shape:", logits.shape)
