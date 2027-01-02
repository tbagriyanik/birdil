---
license: mit
language:
  - tr
  - en
tags:
  - text-classification
  - transformer
  - turkish
  - yes-no-classification
pipeline_tag: text-classification
---

# birdil Small LM

🤗 Hugging Face: https://huggingface.co/tbagriyanik/birdil-small-lm

🌐 Live demo: https://birdil.onrender.com

A small character-level Transformer encoder (~576K parameters) that classifies
Turkish and English texts into three classes:

- `evet / yes`
- `hayır / no`
- `bilmiyorum / unsure`

Built as a lightweight demo for the birdil project with a web UI, PWA support,
and a terminal interface. Math expressions, unit
conversions, and word-count questions are handled by deterministic solvers
before the model is invoked.

Site favicon (`/favicon.ico`) is served as `icon.svg`. Unknown page routes
fall back to `index.html` (SPA) for client-side routing; `/offline` uses the
same styles (`app.css`, favicon, theme color) as the main page.

## Model details

| Property | Value |
|---|---|
| Architecture | 4-layer Transformer encoder + linear head |
| Parameters | 576,515 |
| Tokenizer | Character-level (vocab size 102), no external tokenizer needed |
| Max input length | 64 characters (long inputs are chunked and averaged) |
| Classes | 3 (`evet/yes`, `hayır/no`, `bilmiyorum/unsure`) |
| Training | Class-weighted loss, mixed precision, gradient clipping, early stopping |

## Evaluation

Hold-out sets that do not overlap with training templates, plus an adversarial
set (negation, particles, casing/spacing/typo variants), separate curated and
synthetic user-style sets, and long-input sets.
Metrics use min-confidence thresholding to `unsure`.

| Set | N | Accuracy | Macro-F1 | ECE |
|---|---:|---:|---:|---:|
| realistic (TR/EN) | 67 | 0.746 | 0.751 | 0.166 |
| adversarial | 57 | 0.789 | 0.790 | 0.139 |
| long | 12 | 0.417 | 0.410 | 0.462 |
| long_real | 500 | 0.856 | 0.856 | 0.164 |
| user_curated | 75 | 0.547 | 0.539 | 0.245 |
| user_synthetic | 600 | 0.503 | 0.507 | 0.276 |

Hold-out sets evaluated with `evaluate.py` on `runs/small_lm` (`v20270102-161118`).
The curated user set contains hand-prepared user-style examples; the synthetic
set is generated from templates and must not be treated as a substitute for
real user feedback.

Trained on ~23K generated examples covering Turkish/English negation,
question particles, verb negation, typos and colloquial usage
(v20270102-161118). This is a small demo model — for production use, prefer a
larger multilingual pretrained model with a bigger, more diverse dataset.

## Files

- `model.pt` — model weights
- `config.json` — architecture config
- `tokenizer.json` — character vocabulary
- `label_names.json` — class labels
- `settings.json` — app defaults (device, confidence threshold, memory size)

Web ve CLI aynı `settings.json` dosyasını kullanır. Geri bildirimler
`feedback.json` içinde insan onayı bekleyen havuz olarak saklanır ve otomatik
model eğitimi tetiklemez.

## Usage

```bash
python -m pip install -r requirements.txt
python run_web.py   # or: python run_cli.py
```

`/api/health` model, kuyruk ve bellek durumunu; `/api/model-metrics` ise sürüm
bazlı değerlendirme ve son A/B karşılaştırmasını raporlar.

The app loads model files from `runs/small_lm/`. To use the Hub copy instead,
download this folder's contents into `runs/small_lm/`:

```python
from huggingface_hub import snapshot_download
snapshot_download("tbagriyanik/birdil-small-lm", local_dir="runs/small_lm")
```

## License

MIT — see the project repository for details.
