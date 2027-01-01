"""Confidence calibration: temperature scaling and validation-derived thresholds.

The raw softmax probabilities of a small classifier are usually overconfident.
`fit_temperature` learns a single scalar T on a held-out split so that
softmax(logits / T) better matches empirical accuracy (lower ECE/Brier).
`choose_threshold` then picks the minimum-confidence cutoff on the same split,
where predictions below the cutoff are routed to the unsure class.
"""

import json
import math
import os

import torch
import torch.nn.functional as F

CALIBRATION_FILE = "calibration.json"
UNSURE_INDEX = 2
FALLBACK_MIN_CONFIDENCE = 0.5
# Threshold selection targets a reliable answered accuracy: predictions below
# the cutoff are routed to unsure, so we prefer the lowest cutoff whose
# answered (non-unsure) accuracy reaches this target, provided enough of the
# validation split is still answered.
DEFAULT_TARGET_ANSWERED_ACCURACY = 0.85
DEFAULT_MIN_COVERAGE = 0.5
TEMPERATURE_MIN = 0.05
TEMPERATURE_MAX = 20.0
TEMPERATURE_GRID = 400


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor,
                    num_candidates: int = TEMPERATURE_GRID) -> float:
    """Grid-search the temperature T minimizing NLL of softmax(logits / T).

    A dense geometric grid is used instead of gradient descent so the result is
    deterministic and does not depend on an optimizer's step size.
    """
    grid = torch.exp(torch.linspace(
        math.log(TEMPERATURE_MIN), math.log(TEMPERATURE_MAX),
        num_candidates, device=logits.device))
    labels = labels.to(logits.device)
    best_t, best_nll = 1.0, float("inf")
    for t in grid:
        nll = F.cross_entropy(logits / t, labels).item()
        if nll < best_nll:
            best_nll, best_t = nll, float(t.item())
    return best_t


def apply_temperature(probs: torch.Tensor, logits: torch.Tensor,
                      temperature: float) -> torch.Tensor:
    """Recompute probabilities from logits with a fitted temperature."""
    if temperature == 1.0:
        return probs
    return F.softmax(logits / max(temperature, 1e-3), dim=-1)


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor,
                               bins: int = 15) -> float:
    """Standard ECE: confidence is the max class probability."""
    probs = probs.detach().float().cpu()
    labels = labels.detach().cpu()
    confidences, predictions = probs.max(dim=1)
    correct = (predictions == labels).float()
    n = probs.shape[0]
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        if b == bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if not bool(mask.any()):
            continue
        acc = correct[mask].mean().item()
        conf = confidences[mask].mean().item()
        ece += (mask.sum().item() / n) * abs(acc - conf)
    return ece


def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Multi-class Brier score (lower is better)."""
    probs = probs.detach().float().cpu()
    labels = labels.detach().cpu()
    one_hot = F.one_hot(labels, num_classes=probs.shape[1]).float()
    return ((probs - one_hot) ** 2).sum(dim=1).mean().item()


def nll_score(logits: torch.Tensor, labels: torch.Tensor,
              temperature: float = 1.0) -> float:
    return F.cross_entropy(logits / max(temperature, 1e-3), labels).item()


def choose_threshold(probs: torch.Tensor, labels: torch.Tensor,
                     unsure_index: int = UNSURE_INDEX,
                     step: float = 0.01,
                     target_answered_accuracy: float = None,
                     min_coverage: float = 0.0) -> tuple:
    """Pick the confidence cutoff on the given split.

    Mirrors the runtime rule in run_cli.py/run_web.py: a prediction whose max
    probability is below the threshold is routed to the unsure class.

    Without ``target_answered_accuracy`` the cutoff maximizes plain accuracy
    (ties keep the lowest threshold, i.e. least abstention). With a target, only
    cutoffs whose answered accuracy — measured on the samples that remain
    answered — reaches the target and whose coverage stays above
    ``min_coverage`` are eligible; the eligible cutoff with the highest overall
    accuracy wins. If no cutoff is eligible, falls back to the accuracy-max
    cutoff. Returns (threshold, overall_accuracy_at_threshold).
    """
    probs = probs.detach().float().cpu()
    labels = labels.detach().cpu()
    confidences, predictions = probs.max(dim=1)
    unsure = torch.full_like(predictions, unsure_index)
    num_steps = int(round(1.0 / step))
    best_t, best_acc = 0.0, -1.0
    feasible = []
    for i in range(num_steps + 1):
        t = i * step
        answered = confidences >= t
        final = torch.where(answered, predictions, unsure)
        acc = (final == labels).float().mean().item()
        if acc > best_acc + 1e-12:
            best_acc, best_t = acc, t
        if target_answered_accuracy is not None and bool(answered.any()):
            coverage = answered.float().mean().item()
            if coverage >= min_coverage:
                answered_acc = (predictions[answered]
                                == labels[answered]).float().mean().item()
                if answered_acc >= target_answered_accuracy:
                    feasible.append((acc, t))
    if feasible:
        # Highest overall accuracy among eligible cutoffs; ties keep lowest t.
        return max(feasible, key=lambda item: (item[0], -item[1]))[1], \
            max(item[0] for item in feasible)
    return best_t, best_acc


def threshold_stats(probs: torch.Tensor, labels: torch.Tensor,
                    threshold: float,
                    unsure_index: int = UNSURE_INDEX) -> dict:
    """Coverage and answered accuracy at a given confidence cutoff."""
    probs = probs.detach().float().cpu()
    labels = labels.detach().cpu()
    confidences, predictions = probs.max(dim=1)
    answered = confidences >= threshold
    coverage = answered.float().mean().item()
    answered_acc = ((predictions[answered] == labels[answered])
                    .float().mean().item()) if bool(answered.any()) else 0.0
    final = torch.where(answered, predictions,
                        torch.full_like(predictions, unsure_index))
    return {
        "coverage": coverage,
        "answered_accuracy": answered_acc,
        "overall_accuracy": (final == labels).float().mean().item(),
    }


def calibration_path(dir_path: str) -> str:
    return os.path.join(dir_path, CALIBRATION_FILE)


def save_calibration(dir_path: str, temperature: float,
                     min_confidence: float, metrics: dict = None):
    os.makedirs(dir_path, exist_ok=True)
    payload = {
        "temperature": float(temperature),
        "min_confidence": float(min_confidence),
    }
    if metrics:
        payload["metrics"] = metrics
    with open(calibration_path(dir_path), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_calibration(dir_path: str) -> dict:
    """Return fitted calibration values; empty dict when unavailable."""
    try:
        with open(calibration_path(dir_path), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    try:
        temperature = float(data["temperature"])
        if temperature > 0:
            out["temperature"] = temperature
    except (KeyError, TypeError, ValueError):
        pass
    try:
        min_confidence = float(data["min_confidence"])
        out["min_confidence"] = max(0.0, min(1.0, min_confidence))
    except (KeyError, TypeError, ValueError):
        pass
    return out


def default_min_confidence(dir_path: str) -> float:
    """Validation-derived confidence cutoff, or a safe shared fallback."""
    value = load_calibration(dir_path).get("min_confidence")
    if value is None:
        return FALLBACK_MIN_CONFIDENCE
    return value
