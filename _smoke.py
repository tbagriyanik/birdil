"""Ad-hoc smoke test: load the trained model and classify a few questions."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from model.small_lm import load_model, build_attention_mask
from model.math_solver import solve_math_text

model, tok, labels = load_model("runs/small_lm", device="cpu")

cases = [
    ("Hava güzel mi?", 0),
    ("Telefonun yok mu?", 1),
    ("Saat kaç?", 2),
    ("Ne yapıyorsun?", 2),
    ("2+3 = 5 midir?", 0),
    ("2-3 = -2 midir?", 1),
    ("Is the Earth round?", 0),
    ("Do fish live on land?", 1),
    ("What is your name?", 2),
    ("Sunucu çalışıyor mu?", 0),
    ("Derleme başarısız mı?", 0),
    ("Test geçmedi mi?", 1),
    ("Bugün cumartesi mi?", 0),
    ("Bilmiyorum", 2),
    ("Are you ready?", 0),
    ("Are you unsure?", 1),
]

ok = 0
for text, expect in cases:
    m = solve_math_text(text)
    if m is not None:
        pred = m["label_id"]
        src = "math"
    else:
        ids = torch.tensor([tok.encode(text)])
        mask = build_attention_mask(ids, tok.pad_id)
        pred, probs = model.predict(ids, mask)
        pred = pred.item()
        src = "model"
    mark = "OK " if pred == expect else "MISS"
    ok += pred == expect
    print(
        f"{mark} {text:28s} -> {labels[pred]:20s} (expected {labels[expect]}) [{src}]"
    )

print(f"\n{ok}/{len(cases)} correct")
