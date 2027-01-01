import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.compare_models import compare_reports, _markdown  # noqa: E402


def make_report(accuracy, macro_f1, ece, confusion, per_class, name="set_a"):
    return {
        "checkpoint": f"/models/{name}",
        "version": {"version": name},
        "settings": {"min_confidence": 0.0},
        "overall": {
            "n": 100,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "ece": ece,
            "confusion": confusion,
            "per_class": per_class,
            "non_math": {"n": 90, "accuracy": accuracy},
            "math": {"n": 10, "accuracy": accuracy},
            "extraction_gain": 0.01,
        },
        "sets": {
            "set_a": {
                "n": 100,
                "pipeline_with_extraction": {
                    "n": 100,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "ece": ece,
                    "confusion": confusion,
                    "per_class": per_class,
                    "non_math": {"n": 90, "accuracy": accuracy},
                    "math": {"n": 10, "accuracy": accuracy},
                },
            }
        },
    }


class CompareReportsTests(unittest.TestCase):
    def test_accuracy_and_confusion_deltas(self):
        a = make_report(
            0.80, 0.70, 0.10,
            {"0->1": 5, "1->0": 3, "2->2": 40},
            {"evet/yes": {"support": 40, "correct": 35},
             "hayır/no": {"support": 30, "correct": 25},
             "bilmiyorum/unsure": {"support": 30, "correct": 30}},
            "model_a")
        b = make_report(
            0.90, 0.85, 0.05,
            {"0->1": 2, "1->0": 1, "2->2": 45},
            {"evet/yes": {"support": 40, "correct": 38},
             "hayır/no": {"support": 30, "correct": 28},
             "bilmiyorum/unsure": {"support": 30, "correct": 30}},
            "model_b")
        diff = compare_reports(a, b)
        self.assertAlmostEqual(diff["overall"]["accuracy"]["delta"], 0.10)
        self.assertAlmostEqual(diff["overall"]["macro_f1"]["delta"], 0.15)
        self.assertAlmostEqual(diff["overall"]["ece"]["delta"], -0.05)
        self.assertEqual(diff["sets"][0]["class_correct_delta"]["evet/yes"], 3)
        self.assertEqual(diff["sets"][0]["class_correct_delta"]["hayır/no"], 3)
        set_changes = [item for item in diff["confusion_changes"]
                      if item["set"] == "set_a"]
        self.assertEqual(len(set_changes), 3)
        transitions = {item["transition"]: item for item in set_changes}
        self.assertEqual(transitions["0->1"]["delta"], -3)
        self.assertEqual(transitions["1->0"]["delta"], -2)
        self.assertEqual(transitions["2->2"]["delta"], 5)
        self.assertEqual(diff["confusion_change_count"], 6)
        self.assertIn("Model comparison", _markdown(diff))

    def test_class_errors_only_lists_changes(self):
        a = make_report(0.9, 0.9, 0.01, {"2->2": 100},
                        {"evet/yes": {"support": 50, "correct": 50},
                         "hayır/no": {"support": 50, "correct": 50}},
                        "same")
        b = make_report(0.9, 0.9, 0.01, {"2->2": 100},
                        {"evet/yes": {"support": 50, "correct": 50},
                         "hayır/no": {"support": 50, "correct": 49}},
                        "same2")
        diff = compare_reports(a, b)
        self.assertEqual(len(diff["class_errors"]), 1)
        self.assertEqual(diff["class_errors"][0]["label"], "hayır/no")
        self.assertEqual(diff["class_errors"][0]["delta"], -1)


if __name__ == "__main__":
    unittest.main()