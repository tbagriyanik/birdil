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

# Birdil Small LM

🤗 Hugging Face: https://huggingface.co/tbagriyanik/birdil-small-lm
🌐 Live demo: https://birdil.onrender.com

A small character-level Transformer encoder (~576K parameters) that classifies
Turkish and English texts into three classes:

- `evet / yes`
- `hayır / no`
- `bilmiyorum / unsure`

Built as a lightweight demo for the Birdil project with a web UI, PWA support,
and a terminal interface. Math expressions, unit
conversions, and word-count questions are handled by deterministic solvers
before the model is invoked.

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
set (negation, particles, casing/spacing/typo variants), a real-user-style set
(typos, colloquial, missing punctuation), and a long-input set.
Metrics use min-confidence thresholding to `unsure`.

| Set | N | Accuracy | Macro-F1 |
|---|---|---|---|
| realistic (TR/EN) | 67 | 0.716 | 0.714 |
| adversarial | 49 | 0.735 | 0.738 |
| user (real-style) | 51 | 0.588 | 0.579 |
| long inputs | 6 | 0.500 | 0.413 |

Trained on ~23K generated examples covering Turkish/English negation,
question particles, verb negation, typos and colloquial usage
(v20270101-191951). This is a small demo model — for production use, prefer a
larger multilingual pretrained model with a bigger, more diverse dataset.

## Files

- `model.pt` — model weights
- `config.json` — architecture config
- `tokenizer.json` — character vocabulary
- `label_names.json` — class labels
- `settings.json` — app defaults (device, confidence threshold, memory size)

## Usage

```bash
python -m pip install -r requirements.txt
python run_web.py   # or: python run_cli.py
```

The app loads model files from `runs/small_lm/`. To use the Hub copy instead,
download this folder's contents into `runs/small_lm/`:

```python
from huggingface_hub import snapshot_download
snapshot_download("tbagriyanik/birdil-small-lm", local_dir="runs/small_lm")
```

## License

MIT — see the project repository for details.
