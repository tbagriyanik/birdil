import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.dataset import TEST_DATA  # noqa: E402
from tools.evaluate_pipeline import (  # noqa: E402
    MANIFEST_PATH, _metrics_from_pairs, canonical_rows,
    evaluate_pipeline_rows, manifest_hash, verify_frozen_manifest)


class FakePredictor:
    def __init__(self, mapping):
        self.mapping = mapping

    def predict(self, text, settings, context=None):
        label = self.mapping.get(text, 2)
        probs = [0.1, 0.1, 0.8]
        probs[label] = 0.8
        if label != 0:
            probs[0] = 0.1
        if label != 1:
            probs[1] = 0.1
        if label != 2:
            probs[2] = 0.1
        return {
            "label_id": label,
            "probs": [{"id": i, "prob": probs[i]} for i in range(3)],
            "math": False,
        }


class HarnessMetricTests(unittest.TestCase):
    def test_metrics_known_accuracy_and_confusion(self):
        pairs = [
            ("a", 0, 0, [0.9, 0.05, 0.05], False),
            ("b", 0, 1, [0.2, 0.7, 0.1], False),
            ("c", 1, 1, [0.1, 0.8, 0.1], False),
            ("d", 2, 2, [0.1, 0.1, 0.8], False),
        ]
        metrics = _metrics_from_pairs(pairs)
        self.assertEqual(metrics["n"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["confusion"]["0->1"], 1)
        self.assertGreaterEqual(metrics["ece"], 0.0)
        self.assertLessEqual(metrics["ece"], 1.0)

    def test_canonical_rows_drops_notes(self):
        self.assertEqual(
            canonical_rows([("x", 0, "note"), ("y", 2)]),
            [["x", 0], ["y", 2]])

    def test_pipeline_rows_use_fake_predictor(self):
        rows = [("a", 0), ("b", 0), ("c", 1), ("d", 2)]
        metrics, pairs = evaluate_pipeline_rows(
            FakePredictor({"a": 0, "b": 1, "c": 1, "d": 2}),
            rows, {"min_confidence": 0.0, "max_memory": 10},
            use_extraction=True)
        self.assertEqual(metrics["n"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(len(pairs), 4)


class FrozenManifestTests(unittest.TestCase):
    def test_current_test_data_matches_manifest(self):
        ok, message = verify_frozen_manifest(MANIFEST_PATH, TEST_DATA)
        self.assertTrue(ok, message)

    def test_manifest_detects_changed_rows(self):
        rows = [list(row) for row in TEST_DATA]
        rows[0] = [rows[0][0] + " changed", rows[0][1]]
        ok, message = verify_frozen_manifest(MANIFEST_PATH, rows)
        self.assertFalse(ok)
        self.assertIn("differ", message)

    def test_manifest_hash_matches_stored_hash(self):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            import json
            manifest = json.load(f)
        self.assertEqual(manifest["sha256"], manifest_hash(TEST_DATA))
        self.assertEqual(manifest["count"], len(TEST_DATA))


if __name__ == "__main__":
    unittest.main()