import json
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.calibration import (FALLBACK_MIN_CONFIDENCE, brier_score,
                               choose_threshold, default_min_confidence,
                               expected_calibration_error, fit_temperature,
                               load_calibration, nll_score, save_calibration)


class CalibrationTests(unittest.TestCase):
    def test_fit_temperature_softens_overconfident_errors(self):
        # Third sample is confidently wrong; NLL is minimized by T > 1.
        logits = torch.tensor([
            [8.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 8.0, 0.0],
        ])
        labels = torch.tensor([0, 0, 1, 0])
        temperature = fit_temperature(logits, labels)
        self.assertGreater(temperature, 1.0)
        self.assertLessEqual(nll_score(logits, labels, temperature),
                             nll_score(logits, labels, 1.0) + 1e-6)

    def test_fit_temperature_is_deterministic(self):
        logits = torch.randn(32, 3) * 4
        labels = torch.randint(0, 3, (32,))
        self.assertEqual(fit_temperature(logits, labels),
                         fit_temperature(logits, labels))

    def test_ece_zero_for_perfect_confident_predictions(self):
        probs = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        labels = torch.tensor([0, 1])
        self.assertAlmostEqual(expected_calibration_error(probs, labels), 0.0)

    def test_brier_perfect_predictions(self):
        probs = torch.tensor([[1.0, 0.0, 0.0]])
        labels = torch.tensor([0])
        self.assertAlmostEqual(brier_score(probs, labels), 0.0)

    def test_choose_threshold_zero_keeps_argmax_accuracy(self):
        probs = torch.tensor([
            [0.7, 0.2, 0.1],
            [0.4, 0.35, 0.25],
            [0.1, 0.8, 0.1],
        ])
        labels = torch.tensor([0, 0, 1])
        threshold, acc = choose_threshold(probs, labels)
        argmax_acc = (probs.argmax(dim=1) == labels).float().mean().item()
        # The chosen threshold can never do worse than plain argmax (t=0).
        self.assertGreaterEqual(acc, argmax_acc - 1e-9)
        self.assertTrue(0.0 <= threshold <= 1.0)

    def test_choose_threshold_routes_low_confidence_to_unsure(self):
        # Sample 2 is wrong but confident; sample 1 is unsure-labelled.
        probs = torch.tensor([
            [0.8, 0.1, 0.1],
            [0.45, 0.4, 0.15],   # argmax=0, label=2 -> wrong either way
            [0.05, 0.9, 0.05],
        ])
        labels = torch.tensor([0, 2, 1])
        threshold, acc = choose_threshold(probs, labels)
        # With t > 0.45 sample 2 becomes unsure (correct); sample 1 stays wrong.
        self.assertGreaterEqual(acc, 2 / 3 - 1e-9)

    def test_choose_threshold_target_answered_accuracy(self):
        # Sample 2 is unsure-labelled with moderate confidence; abstaining on
        # it makes every answered prediction correct.
        probs = torch.tensor([
            [0.95, 0.03, 0.02],
            [0.05, 0.90, 0.05],
            [0.55, 0.25, 0.20],
        ])
        labels = torch.tensor([0, 1, 2])
        threshold, acc = choose_threshold(
            probs, labels, target_answered_accuracy=0.9, min_coverage=0.5)
        self.assertGreater(threshold, 0.5)
        self.assertAlmostEqual(acc, 1.0)

    def test_threshold_stats(self):
        from model.calibration import threshold_stats
        probs = torch.tensor([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25]])
        labels = torch.tensor([0, 1])
        stats = threshold_stats(probs, labels, 0.5)
        self.assertAlmostEqual(stats["coverage"], 0.5)
        self.assertAlmostEqual(stats["answered_accuracy"], 1.0)
        self.assertAlmostEqual(stats["overall_accuracy"], 0.5)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_calibration(tmp, 1.7, 0.42,
                             {"ece_raw": 0.1, "ece_calibrated": 0.05})
            loaded = load_calibration(tmp)
            self.assertAlmostEqual(loaded["temperature"], 1.7)
            self.assertAlmostEqual(loaded["min_confidence"], 0.42)
            self.assertTrue(os.path.isfile(
                os.path.join(tmp, "calibration.json")))

    def test_load_calibration_missing_or_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_calibration(tmp), {})
            self.assertEqual(default_min_confidence(tmp),
                             FALLBACK_MIN_CONFIDENCE)
            with open(os.path.join(tmp, "calibration.json"), "w") as f:
                json.dump({"temperature": -1, "min_confidence": "x"}, f)
            self.assertEqual(load_calibration(tmp), {})

    def test_default_min_confidence_uses_saved_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_calibration(tmp, 2.0, 0.33)
            self.assertAlmostEqual(default_min_confidence(tmp), 0.33)


if __name__ == "__main__":
    unittest.main()
