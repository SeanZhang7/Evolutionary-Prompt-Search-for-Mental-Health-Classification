"""Check that the batching benchmark measures per-post agreement."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment.matched_batch_benchmark import compare_runs


class BatchComparisonTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {}
        for mode, positive in (("binary", "depression"), ("three_class", "moderate")):
            labels = ["not_depression", positive, positive]
            if mode == "three_class":
                labels.append("severe")
            rows = [{"PID": f"dev_pid_{i}", "gold": label, "prediction": label, "finish_reason": "stop"}
                    for i, label in enumerate(labels)]
            rows[1]["prediction"] = "not_depression"
            self.baseline[mode] = {
                "predictions": rows,
                "macro_f1": 2 / 3 if mode == "binary" else 7 / 9,
                "elapsed_seconds": 20.0,
            }
        self.concurrent = deepcopy(self.baseline)

    def test_identical_predictions_and_speed_per_mode(self):
        self.concurrent["binary"]["elapsed_seconds"] = 8.0
        self.concurrent["three_class"]["elapsed_seconds"] = 10.0
        report = compare_runs(self.baseline, self.concurrent)
        for mode, n, speedup in (("binary", 3, 2.5), ("three_class", 4, 2.0)):
            with self.subTest(mode=mode):
                self.assertEqual(report[mode]["n"], n)
                self.assertEqual(report[mode]["matching_predictions"], n)
                self.assertEqual(report[mode]["mismatches"], [])
                self.assertAlmostEqual(report[mode]["speedup"], speedup)

    def test_equal_macro_f1_can_hide_changed_predictions(self):
        rows = self.concurrent["binary"]["predictions"]
        rows[1]["prediction"], rows[2]["prediction"] = rows[2]["prediction"], rows[1]["prediction"]
        report = compare_runs(self.baseline, self.concurrent)["binary"]
        self.assertAlmostEqual(report["baseline_macro_f1"], report["concurrent_macro_f1"])
        self.assertEqual(report["matching_predictions"], 1)
        self.assertEqual(len(report["mismatches"]), 2)

    def test_rejects_misaligned_posts_and_labels(self):
        for change in ("reorder", "missing", "changed_gold"):
            with self.subTest(change=change):
                concurrent = deepcopy(self.baseline)
                rows = concurrent["three_class"]["predictions"]
                if change == "reorder":
                    # Both posts have the same gold label, but different PIDs.
                    rows[1], rows[2] = rows[2], rows[1]
                elif change == "missing":
                    rows.pop()
                else:
                    rows[1]["gold"] = "severe"
                with self.assertRaises(ValueError):
                    compare_runs(self.baseline, concurrent)


if __name__ == "__main__":
    unittest.main()
