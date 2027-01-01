import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.reports import eval_report_markdown, train_report_markdown, write_report
from model.versioning import (archive_model, new_version, read_version,
                              report_paths, reports_dir, versions_dir,
                              write_version)


class VersioningTests(unittest.TestCase):
    def test_new_version_format(self):
        version = new_version()
        self.assertTrue(version.startswith("v"))
        self.assertGreater(len(version), 3)

    def test_write_read_version_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = {"version": "v1", "best_eval_acc": 0.9}
            write_version(tmp, payload)
            self.assertEqual(read_version(tmp)["best_eval_acc"], 0.9)
            self.assertTrue(os.path.isfile(
                os.path.join(tmp, "version.json")))

    def test_read_version_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(read_version(tmp), {})

    def test_archive_copies_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = os.path.join(tmp, "small_lm")
            os.makedirs(model_dir)
            for name in ("model.pt", "tokenizer.json", "config.json",
                         "calibration.json"):
                with open(os.path.join(model_dir, name), "w") as f:
                    f.write("x")
            # settings.json is runtime state and must not be archived.
            with open(os.path.join(model_dir, "settings.json"), "w") as f:
                json.dump({"min_confidence": 0.3}, f)
            target = archive_model(model_dir, versions_dir(tmp),
                                   version="v20270101-000000")
            self.assertTrue(os.path.isfile(os.path.join(target, "model.pt")))
            self.assertTrue(os.path.isfile(
                os.path.join(target, "calibration.json")))
            self.assertFalse(os.path.exists(
                os.path.join(target, "settings.json")))
            self.assertTrue(os.path.isdir(os.path.join(tmp, "versions")))

    def test_report_paths(self):
        json_path, md_path = report_paths("/tmp/reports", "train", "v1")
        self.assertTrue(json_path.endswith(".json"))
        self.assertTrue(md_path.endswith(".md"))
        self.assertIn("train_v1", json_path)


class ReportTests(unittest.TestCase):
    def _train_payload(self):
        return {
            "kind": "train",
            "version": "v20270101-000000",
            "created_at": "2027-01-01T00:00:00+00:00",
            "git": "abc1234",
            "device": "cuda",
            "torch": "2.14.1",
            "args": {"epochs": 30, "batch_size": 128, "lr": 0.0015,
                     "max_len": 64, "d_model": 128},
            "data": {"train": 100, "eval": 30, "vocab": 100,
                     "classes": {"0": "evet/yes"}},
            "model": {"num_params": 576515},
            "best_eval_acc": 0.85,
            "best_eval_loss": 0.4,
            "epochs_run": 12,
            "stopped_early": True,
            "history": [{"epoch": 1, "train_loss": 1.0, "train_acc": 0.5,
                         "eval_loss": 0.9, "eval_acc": 0.6, "lr": 0.001}],
            "calibration": {"temperature": 1.2, "min_confidence": 0.5,
                            "ece_raw": 0.1, "ece_calibrated": 0.05,
                            "brier_raw": 0.3, "brier_calibrated": 0.28,
                            "nll_raw": 0.5, "nll_calibrated": 0.48,
                            "threshold_coverage": 0.9,
                            "threshold_answered_accuracy": 0.87},
        }

    def test_train_markdown_and_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = self._train_payload()
            json_path, md_path = write_report(
                tmp, "train", payload, train_report_markdown(payload),
                file_version="")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))
            text = open(md_path, encoding="utf-8").read()
            self.assertIn("v20270101-000000", text)
            self.assertIn("0.8500", text)
            self.assertIn("temperature", text)
            saved = json.load(open(json_path, encoding="utf-8"))
            self.assertEqual(saved["version"], "v20270101-000000")

    def test_eval_markdown(self):
        report = {
            "model_version": "v1",
            "model_dir": "/x",
            "device": "cpu",
            "results": {
                "realistic": {
                    "n": 2, "accuracy": 0.5, "macro_f1": 0.5,
                    "ece": 0.1, "brier": 0.2,
                    "per_class": {0: {"precision": 1.0, "recall": 1.0,
                                      "f1": 1.0, "support": 1},
                                  1: {"precision": 0.0, "recall": 0.0,
                                      "f1": 0.0, "support": 1},
                                  2: {"precision": 0.0, "recall": 0.0,
                                      "f1": 0.0, "support": 0}},
                    "errors": [{"text": "q", "expected": "evet/yes",
                                "predicted": "hayır/no", "probs": [0.7, 0.2, 0.1],
                                "note": "n"}],
                },
            },
        }
        text = eval_report_markdown(report)
        self.assertIn("realistic", text)
        self.assertIn("evet/yes", text)
        self.assertIn("`q`", text)


if __name__ == "__main__":
    unittest.main()
