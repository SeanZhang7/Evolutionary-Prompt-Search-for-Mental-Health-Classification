"""Regression tests for matched-search feedback inputs. No GPU or model files needed."""

import json
import unittest
from types import SimpleNamespace

from experiment.matched_operators import Proposer, excerpt, sample_mistakes
from scripts.depsign_evaluator import task_spec


class CharacterTokenizer:
    """A token per Unicode character makes exact boundary cases deterministic."""

    def __call__(self, text, **kwargs):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages, ensure_ascii=False)


def search_receipt(mode):
    rows = [{"PID": str(i), "Label": label, "Text data": f"PRIVATE_SEARCH_{i}"}
            for i, label in enumerate(("not depression", "moderate", "severe", "moderate"))]
    mapping = task_spec(mode)["label_mapping"]
    predictions = [{"PID": r["PID"], "gold": mapping[r["Label"]], "prediction": "INVALID"} for r in rows]
    predictions[-1]["prediction"] = predictions[-1]["gold"]
    evaluation = SimpleNamespace(tokenizer=CharacterTokenizer(), label_mode=mode,
                                 splits={"search": rows, "confirmation": [{"Text data": "PRIVATE_VALIDATION"}]})
    return evaluation, {"predictions": predictions}


class MatchedFeedbackTests(unittest.TestCase):
    def test_511_512_513_tokens(self):
        for length in (511, 512, 513):
            with self.subTest(length=length):
                text = " " + "界" * (length - 2) + "\n"
                self.assertEqual(excerpt(text, CharacterTokenizer()), (text[:512], length, min(length, 512)))

    def test_one_wrong_search_example_per_mapped_label(self):
        for mode in ("binary", "three_class"):
            with self.subTest(mode=mode):
                evaluation, metrics = search_receipt(mode)
                errors, audit = sample_mistakes(evaluation, metrics, 17)
                labels = task_spec(mode)["labels"]
                self.assertCountEqual([e["gold"] for e in errors], labels)
                self.assertEqual(len(errors), len(labels))
                self.assertTrue(all(e["prediction"] == "INVALID" and "PID" not in e for e in errors))
                self.assertTrue(all(e["excerpt"] in {"PRIVATE_SEARCH_0", "PRIVATE_SEARCH_1", "PRIVATE_SEARCH_2"}
                                    for e in errors))
                self.assertTrue(all("excerpt" not in e and e["PID"] in {"0", "1", "2"} for e in audit))
                self.assertEqual((errors, audit), sample_mistakes(evaluation, metrics, 17))

    def test_instruction_feedback_exposes_examples_only_to_critic(self):
        evaluation, metrics = search_receipt("binary")
        labels = task_spec("binary")["labels"]
        limits = {"instruction": {"max_tokens": 256}}
        parser = Proposer(evaluation, {"labels": labels}, limits, {},
                          {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 128})
        original = {"task_definition": "Fixed task.", "label_definition": {k: k for k in labels},
                    "instruction": "Prior procedure."}
        parent = {"id": "p", "components": original}
        calls = []

        def send(role, request):
            messages = request["messages"]
            calls.append((role, messages[0]["content"], json.loads(messages[1]["content"])))
            text = "Use a transferable distinction." if role == "critique" else '{"instruction":"Compare alternatives."}'
            return {"request_error": None, "finish_reason": "stop", "reasoning": None, "raw_output": text}

        edited, audit = parser.propose("instruction_feedback", [parent], {"parent": 0}, 11, 1, 0,
                                       lambda _: metrics, send)
        self.assertEqual([c[0] for c in calls], ["critique", "editing"])
        self.assertEqual([c[2]["parent"] for c in calls], [original, original])
        self.assertIn("instruction field only", calls[0][1])
        self.assertIn("PRIVATE_SEARCH_", json.dumps(calls[0][2]["errors"]))
        self.assertNotIn("PRIVATE_SEARCH_", json.dumps([calls[1], edited, audit]))
        self.assertNotIn("PRIVATE_VALIDATION", json.dumps(calls))
        self.assertEqual(edited, {**original, "instruction": "Compare alternatives."})
        self.assertEqual(audit["changed_components"], ["instruction"])


if __name__ == "__main__":
    unittest.main()
