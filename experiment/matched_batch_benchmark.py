"""Measure fixed dev100 predictions and latency across server concurrency settings."""
import argparse
from copy import copy
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment import feedback, search
from experiment.matched_search import MODES, Study
from scripts import component_prompts as cp, depsign_evaluator as ev


def compare_runs(baseline, concurrent):
    if baseline.keys() != concurrent.keys():
        raise ValueError("The runs cover different label modes")
    comparison = {}
    for mode, original in baseline.items():
        trial = concurrent[mode]
        if original.get("candidate_sha256") != trial.get("candidate_sha256"):
            raise ValueError(f"{mode}: benchmark prompts differ")
        expected = original["predictions"]
        actual = trial["predictions"]
        if len(expected) != len(actual):
            raise ValueError(f"{mode}: different prediction counts")
        mismatches = []
        for ref, new in zip(expected, actual):
            if (ref["PID"], ref["gold"]) != (new["PID"], new["gold"]):
                raise ValueError(f"{mode}: post IDs or gold labels differ")
            if ref["prediction"] != new["prediction"]:
                mismatches.append(dict(PID=ref["PID"], baseline=ref["prediction"],
                                       concurrent=new["prediction"]))
        comparison[mode] = dict(n=len(actual), matching_predictions=len(actual) - len(mismatches),
                                mismatches=mismatches, baseline_macro_f1=original["macro_f1"],
                                concurrent_macro_f1=trial["macro_f1"],
                                speedup=original["elapsed_seconds"] / trial["elapsed_seconds"])
    return comparison


def measure(output, mode, max_num_seqs):
    study = Study(output / "inputs", mode)
    study.preflight()
    evaluation = copy(study.evaluation)
    if max_num_seqs > 1:
        evaluation.workers = max_num_seqs
    # Warm both configurations with the same four independent posts and a
    # different founder before timing one complete, uncached fitness evaluation.
    warmup = copy(evaluation)
    warmup.splits = {"search": evaluation.splits["search"][:4]}
    warm_components = study.initial[1]["components"]
    warmup.template = cp.render_template(warm_components, study.fixed)
    feedback.check_metrics(warmup.evaluate(warm_components["instruction"]), warmup, "search")

    founder = study.initial[0]
    evaluation.template = cp.render_template(founder["components"], study.fixed)
    start = perf_counter()
    metrics = evaluation.evaluate(founder["components"]["instruction"])
    elapsed = perf_counter() - start
    feedback.check_metrics(metrics, evaluation, "search")
    return dict(elapsed_seconds=elapsed, workers=evaluation.workers, max_num_seqs=max_num_seqs,
                candidate_sha256=founder["combination_sha256"], macro_f1=metrics["macro_f1"],
                predictions=metrics["predictions"], classification_requests=metrics["classification_requests"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-num-seqs", type=int, choices=(1, 8, 16, 32), required=True)
    parser.add_argument("--baseline-seqs", type=int, choices=(1, 8), default=1)
    args = parser.parse_args()
    if args.max_num_seqs < args.baseline_seqs:
        parser.error("The measured concurrency must be at least the baseline")
    ev.BASE_URL = os.environ.get("PROMPT_SEARCH_BASE_URL", ev.BASE_URL)
    results = {mode: measure(args.output, mode, args.max_num_seqs) for mode in MODES}
    search.save(args.output / f"seqs-{args.max_num_seqs}.json", results)
    if args.max_num_seqs != args.baseline_seqs:
        baseline = search.read(args.output / f"seqs-{args.baseline_seqs}.json")
        report = compare_runs(baseline, results)
        filename = "comparison.json" if (args.baseline_seqs, args.max_num_seqs) == (1, 8) else (
            f"comparison-{args.baseline_seqs}-vs-{args.max_num_seqs}.json")
        search.save(args.output / filename, report)
        for mode, row in report.items():
            print(f"{mode}: {row['matching_predictions']}/{row['n']} matching predictions, "
                  f"{row['speedup']:.2f}x classification speed", flush=True)


if __name__ == "__main__":
    main()
