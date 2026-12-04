"""Exercise matched-search orchestration on deterministic synthetic model outputs."""

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiment import matched_report, matched_search as runner, search
from scripts import component_ga, depsign_evaluator as ev


class SyntheticModel:
    """Synthetic valid, duplicate and invalid proposals with auditable classification requests."""

    def __init__(self, root, mode):
        self.root = root
        self.label_mode = mode
        self.labels = ev.task_spec(mode)["labels"]
        self.mapping = ev.task_spec(mode)["label_mapping"]
        raw = ("not depression", "moderate", "severe")
        self.splits = {split: [{"PID": f"{split}-{i}", "Label": raw[i % 3]} for i in range(n)]
                       for split, n in (("search", 100), ("confirmation", 300))}
        self.evaluations = Counter()
        self.proposed = defaultdict(list)
        self.interrupt_at = None

    def evaluate(self, instruction, split):
        if split == "confirmation":
            for mode in runner.MODES:
                if not (self.root / mode / "confirmation_winners.json").exists():
                    raise AssertionError("Validation accessed before both rosters were frozen")
        self.evaluations[split, instruction] += 1
        kind, number = instruction.split()
        correct = 25 if kind == "founder" else 35 + 5 * int(number)
        records = []
        for i, row in enumerate(self.splits[split]):
            gold = self.mapping[row["Label"]]
            other = self.labels[(self.labels.index(gold) + 1) % len(self.labels)]
            records.append(dict(PID=row["PID"], gold=gold, prediction=gold if i % 100 < correct else other))
        return {**ev.calculate_metrics(records, self.label_mode), "predictions": records,
                "classification_requests": len(records), "usage": {}}

    def propose(self, family, parents, roles, seed, generation, slot, score_receipt, send):
        self.proposed[family, seed].append((generation, slot))
        if (generation, slot) == self.interrupt_at:
            self.interrupt_at = None
            raise RuntimeError("simulated interrupted generation")
        audit = {"parent_roles": {name: parents[i]["id"] for name, i in roles.items()}}
        if slot == 9:
            return None, {**audit, "invalid_reason": "synthetic malformed proposal"}
        if family.endswith("feedback") and slot == 0:
            receipt = score_receipt(parents[roles["parent"]])
            assert len(receipt["predictions"]) == 100
        components = {**parents[0]["components"], "task_definition": "Classify.",
                      "instruction": f"child {generation}"}
        if family == "component_ga" and slot == 1:
            components["task_definition"] = "Alternative task wording."
        return components, audit


def synthetic_study(root, mode, arms, seeds):
    study = runner.Study.__new__(runner.Study)
    study.directory = root / mode
    study.directory.mkdir()
    study.evaluation = model = SyntheticModel(root, mode)
    study.fixed = {"labels": model.labels, "few_shot_intro": "", "examples": [], "examples_sha256": "fixed",
                   "required_output": "Return a label."}
    base = {"task_definition": "Classify.", "label_definition": {label: label for label in model.labels}}
    study.initial = [component_ga.individual(f"g0_{i + 1}", {**base, "instruction": f"founder {i}"},
                                             study.fixed, i, generation=0) for i in range(10)]
    study.proposer = model
    study.diversity = runner.Diversity(study.initial, model.labels)
    study.preflight = lambda: None
    manifest = {split: {"ids": [r["PID"] for r in rows]} for split, rows in model.splits.items()}
    manifest["scope"] = "Synthetic development records"
    study.protocol = {"mode": mode, "arms": arms, "seeds": seeds, "population": 10, "generations": 10,
                      "protocol_hash": f"mock-{mode}", "manifest": manifest,
                      "comparators": {a: "instruction_ga_wheel_elite" for a in arms}}
    search.save(study.directory / "protocol.json", study.protocol)
    return study


class MatchedSearchTests(unittest.TestCase):
    def test_matrix_and_parent_roles(self):
        self.assertEqual((len(runner.ARMS), len(runner.SHARDS), len(set(runner.SHARDS))), (19, 114, 114))
        self.assertEqual(set(runner.SHARDS), set(product(runner.MODES, runner.ARMS, (11, 29, 47))))
        parents = [{"id": f"p{i}", "macro_f1": i / 10, "creation_order": i} for i in range(10)]
        choices = {name: runner.parent_roles(arm, parents, 11, 1) for name, arm in runner.ARMS.items()}
        for name, arm in runner.ARMS.items():
            self.assertEqual(len(choices[name]), 10)
            if arm.parents in ("random", "wheel", "tour"):
                self.assertEqual(choices[name], choices[f"instruction_ga_{arm.parents}_elite"])
                for pair in choices[name]:
                    self.assertTrue(all(0 <= i < 10 for i in pair.values()))
                    if arm.parents == "random":
                        self.assertNotEqual(pair["parent_a"], pair["parent_b"])
            elif arm.parents == "each":
                self.assertEqual(choices[name], [{"parent": i} for i in range(10)])
            elif arm.parents == "none":
                self.assertEqual(choices[name], [{}] * 10)
            else:
                for i, roles in enumerate(choices[name]):
                    self.assertEqual((roles["target"], roles["best"]), (i, 9))
                    self.assertEqual(len({i, roles["donor_a"], roles["donor_b"]}), 3)

    def test_search_resume_deduplicate_freeze_confirm_and_report(self):
        # Each proposal family and each survivor rule. Test the complete shard matrix above.
        arms = ["instruction_ga_wheel_elite", "instruction_ga_wheel_tournament", "de", "independent",
                "instruction_feedback", "component_ga_wheel_elite", "component_feedback",
                "component_ga_pareto_prediction"]
        seeds = [11, 29]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            studies = {m: synthetic_study(root, m, arms, seeds) for m in runner.MODES}
            def study_for_mode(path, mode, max_num_seqs):
                self.assertEqual(max_num_seqs, 8)
                return studies[mode]
            self.enterContext(patch.object(runner, "Study", side_effect=study_for_mode))
            self.enterContext(patch.object(runner.os, "umask"))
            self.enterContext(redirect_stdout(StringIO()))

            def cli(stage, *options):
                with patch.object(sys, "argv", ["matched_search", "--output", str(root), "--max-num-seqs", "8",
                                                "--stage", stage, *options]):
                    runner.main()

            mode, arm, seed = "binary", arms[0], seeds[0]
            first = studies[mode]
            checkpoint = root / mode / "arms" / arm / f"{seed}.json"
            first.proposer.interrupt_at = (3, 4)
            with self.assertRaisesRegex(RuntimeError, "interrupted generation"):
                cli("search", "--index", str(runner.SHARDS.index((mode, arm, seed))))
            partial = search.read(checkpoint)
            self.assertEqual([g["generation"] for g in partial["generation_metrics"]], [0, 1, 2])
            cli("search", "--mode", mode, "--arm", arm, "--seed", str(seed))
            finished = search.read(checkpoint)
            self.assertEqual(partial["generation_metrics"], finished["generation_metrics"][:3])
            self.assertEqual(len(finished["evaluated"]), 20)
            self.assertEqual(Counter(e["status"] for e in finished["events"]),
                             {"evaluated": 10, "duplicate": 80, "invalid": 10})
            self.assertEqual(first.proposer.evaluations["search", "child 3"], 1)
            self.assertEqual(first.proposer.proposed["instruction_ga", seed].count((1, 0)), 1)
            self.assertEqual(first.proposer.proposed["instruction_ga", seed].count((3, 0)), 2)

            tasks = list(product(runner.MODES, arms, seeds))
            for triple in tasks[1:-1]:
                cli("search", "--index", str(runner.SHARDS.index(triple)))
            with self.assertRaises((FileNotFoundError, ValueError)):
                cli("confirm")
            self.assertFalse(any(split == "confirmation" for s in studies.values()
                                 for split, _ in s.proposer.evaluations))
            cli("search", "--index", str(runner.SHARDS.index(tasks[-1])))
            for triple in tasks:
                directory, method, s = triple
                state = search.read(root / directory / "arms" / method / f"{s}.json")
                self.assertEqual((state["status"], len(state["generation_metrics"])), ("complete", 11))
                self.assertTrue(all(len(set(row["retained"])) == 10 for row in state["generation_metrics"]))
                if method == "component_ga_wheel_elite":
                    # Equal instructions with different task definitions are distinct individuals.
                    scored = [c for c in state["evaluated"] if c["generation"] == 1]
                    self.assertEqual(len(scored), 2)
                    self.assertEqual(scored[0]["instruction"], scored[1]["instruction"])
                    self.assertNotEqual(scored[0]["combination_sha256"], scored[1]["combination_sha256"])
                if method == "de":
                    before, after = state["generation_metrics"][:2]
                    self.assertEqual(after["retained"], ["g1_1", *before["retained"][1:]])

            cli("freeze")
            cli("confirm")
            cli("confirm")
            with patch.object(matched_report, "_plot_seed_curves") as plot:
                cli("report")
            self.assertEqual(plot.call_count, 2 * len(arms))
            self.assertTrue((root / "results.md").is_file())
            for m, study in studies.items():
                roster = search.read(root / m / "confirmation_winners.json")["winner_records"]
                self.assertEqual(len(roster), (len(arms) + 1) * len(seeds))
                self.assertEqual({r["components"]["instruction"] for r in roster}, {"founder 0", "child 10"})
                calls = {text: n for (split, text), n in study.proposer.evaluations.items() if split == "confirmation"}
                self.assertEqual(calls, {"founder 0": 1, "child 10": 1})
                report = search.read(root / m / "confirmation.json")
                self.assertEqual((report["unique_prompts"], report["winner_slots"]), (2, len(roster)))
                self.assertTrue(all(r["n"] == 300 for r in report["results"]))


if __name__ == "__main__":
    unittest.main()
