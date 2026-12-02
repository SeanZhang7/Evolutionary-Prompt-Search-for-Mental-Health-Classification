"""Focused CPU checks for novelty scoring and joint NSGA-II compatibility."""
from itertools import combinations
import json
from math import log
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment.matched_diversity import Diversity, METRICS
from scripts import multiobjective


def candidate(i, text, predictions, f1):
    return {"id": str(i), "creation_order": i, "macro_f1": f1, "prediction_vector": predictions,
            "components": {"task_definition": text, "label_definition": {"x": text}, "instruction": text}}


class DiversityTests(unittest.TestCase):
    def setUp(self):
        self.pool = [candidate(i, s, p, f) for i, (s, p, f) in enumerate((
            ("a common short phrase", ["x", "x", "x", "x"], 0.9),
            ("another short phrase", ["x", "x", "x", "y"], 0.8),
            ("third candidate", ["x", "x", "y", "y"], 0.4),
            ("totally new words", ["x", "y", "y", "y"], 0.3),
            ("future unseen words", ["y", "y", "y", "y"], 0.1),
        ))]
        self.model = Diversity(self.pool[:3], ["x"])

    def test_neighbors_are_other_candidates_and_distance_is_symmetric(self):
        self.assertEqual(set(self.model.describe(self.pool)), {"tfidf", "bleu", "prediction", "jaccard"})
        for metric in METRICS:
            for a, b in combinations(self.pool, 2):
                d = self.model._distance(a, b, metric)
                self.assertTrue(0.0 <= d <= 1.0)
                self.assertEqual(d, self.model._distance(b, a, metric))
            retained, audit = self.model.select(self.pool, 3, metric)
            self.assertEqual(len(retained), 3)
            self.assertEqual(audit["selected"], [p["id"] for p in retained])
            json.dumps(audit, allow_nan=False)
            for entry in audit["candidates"]:
                self.assertNotIn(entry["id"], entry["nearest_ids"])
                self.assertEqual(len(entry["nearest_ids"]), 3)
                scores = sorted(self.model._distance(self.pool[int(entry["id"])], other, metric)
                                for other in self.pool if other["id"] != entry["id"])
                self.assertAlmostEqual(entry["novelty"], sum(scores[:3]) / 3)
        self.assertAlmostEqual(self.model.describe(self.pool)["prediction"], 0.5)
        for metric in METRICS:
            a, b = self.pool[0], self.pool[1]
            if metric.startswith("prediction_"):
                self.assertAlmostEqual(self.model._distance(a, b, metric),
                                       0.5 * self.model._distance(a, b, "prediction")
                                       + 0.5 * self.model._distance(a, b, metric.split("_", 1)[1]))

    def test_thirty_documents_for_frozen_idf(self):
        initial = [candidate(i, f"rating {i}", [], 0) for i in range(10)]
        for item in initial:
            item["components"].update(task_definition="shared task", label_definition={"x": "shared label"})
        d = Diversity(initial, ["x"])
        self.assertAlmostEqual(d.unseen_idf, 1 + log(31))
        self.assertAlmostEqual(d.idf["shared"], 1 + log(31/21))
        self.assertAlmostEqual(d.idf["task"], 1 + log(31/11))
        self.assertAlmostEqual(d.idf["3"], 1 + log(31/2))

    def test_extremes_duplicates_and_invalids(self):
        other = candidate(5, "wholly different wording", ["y", "y", "y", "INVALID"], 0.1)
        self.assertAlmostEqual(self.model._distance(self.pool[0], other, "prediction"), 0.75)
        copied = {**self.pool[0], "id": "new"}
        for metric in METRICS:
            self.assertAlmostEqual(self.model._distance(self.pool[0], copied, metric), 0.)
        kept, audit = self.model.select(self.pool[:1], 1, "prediction")
        self.assertEqual(len(kept), 1)
        self.assertEqual(audit["k"], 0)
        self.assertEqual(audit["candidates"][0]["novelty"], 0)
        self.assertEqual(self.model._text_distance("tfidf", "unseenword", "othertoken"), 1)
        self.assertAlmostEqual(self.model._text_distance("tfidf", "!", "?"), 0.)
        self.assertAlmostEqual(self.model._text_distance("tfidf", "!", "abc"), 1.)

    def test_nsga2_balances_final_front(self):
        pool = [candidate(0, "a", ["a", "a", "a"], 0.3),
                candidate(1, "b", ["a", "a", "a"], 0.4),
                candidate(2, "c", ["a", "a", "a"], 0.9),
                candidate(3, "d", ["b", "b", "b"], 0.1)]
        kept, audit = self.model.select(pool, 2, "prediction")
        self.assertEqual({p["id"] for p in kept}, {"2", "3"})
        self.assertEqual(audit["fronts"][0], ["2", "3"])
        self.assertEqual(len(pool), 4)

    def test_joint_default_selection_unchanged(self):
        scores = [("a", 1, 0), ("b", 0, 1), ("c", 0.5, 0.5), ("d", 0.4, 0.4),
                  ("a", 1, 1), ("e", 0.5, 0.5), ("f", 0.1, 0.2)]
        population = [{"id": i, "instruction": text, "creation_order": i, "fitness": {"depsign": a, "dreaddit": b}}
                      for i, (text, a, b) in enumerate(scores)]
        self.assertEqual(multiobjective.rank_and_crowding(population)[0], [[4], [0, 1, 2, 5], [3], [6]])
        self.assertEqual([p["id"] for p in multiobjective.select_survivors(population, 3)], [0, 1, 2])

if __name__ == "__main__":
    unittest.main()
