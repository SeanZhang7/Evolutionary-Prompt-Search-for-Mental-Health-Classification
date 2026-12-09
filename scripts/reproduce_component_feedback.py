"""Reproduce the three-class DepSign whole-prompt feedback experiment."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODE = "three_class"
METHOD = "component_feedback"
DEFAULT_WORK = ROOT / "experiment/runs/reproduce_three_class_component_feedback"


def prepare(work_dir):
    from scripts import matched_search as matched

    if matched.ev.CONTEXT_TOKENS != 8192:
        raise ValueError("This experiment uses PROMPT_SEARCH_CONTEXT_TOKENS=8192")
    model = ROOT / "LLM/Qwen3.5-9B"
    weights = matched.search.read(model / "model.safetensors.index.json")["weight_map"]
    if not weights:
        raise ValueError(f"No weight shards listed in {model}/model.safetensors.index.json")
    for filename in sorted(set(weights.values())):
        shard = model / filename
        if not shard.is_file() or shard.stat().st_size == 0:
            raise ValueError(f"Missing or empty Qwen model shard: {shard}")
    selection_path = work_dir / "selection.json"
    if (work_dir / MODE / "protocol.json").exists() and not selection_path.exists():
        raise ValueError("Use --stage report to read a matched-suite archive, or choose a fresh --work-dir")

    # Study pins the shared matched protocol for cache and checkpoint verification.
    # This selection records the single experiment to execute from that protocol.
    matched.pin(selection_path, dict(task="depsign", mode=MODE, method=METHOD, seeds=list(matched.SEEDS),
                                     generations=matched.GENERATIONS, population=matched.POPULATION,
                                     confirmation_reference="G0"))
    study = matched.Study(work_dir, MODE, max_num_seqs=8)
    for candidate in study.initial:
        parts = candidate["components"]
        template = matched.cp.render_template(parts, study.fixed)
        for rows in study.evaluation.splits.values():
            matched.ev.prepare_candidate(parts["instruction"], rows, study.evaluation.tokenizer,
                                         task_template=template, label_mode=MODE)
    print(f"Prepared {MODE} {METHOD}, seeds {matched.SEEDS}, G0–G{matched.GENERATIONS}, "
          "100 search and 300 confirmation posts.", flush=True)
    return study


def run(study):
    from scripts import matched_search as matched
    from scripts.matched.feedback_service import feedback_endpoint

    directory = study.directory
    if (directory / "confirmation.json").is_file() and (directory / "confirmation_cost.json").is_file():
        if matched.search.read(directory / "confirmation.json")["status"] == "complete":
            print("Rebuilding outputs from completed confirmation.", flush=True)
            return

    with feedback_endpoint(directory.parent) as base_url:
        matched.ev.BASE_URL = base_url
        study.preflight()
        for seed in matched.SEEDS:
            matched.evolve(study, METHOD, seed)
        # The matched freeze/confirm functions take the list of methods to compare.
        # Restrict that list before looking at any confirmation labels or scores.
        protocol = {**study.protocol, "arms": [METHOD], "comparators": {METHOD: "G0"}}
        matched.matched_report.freeze(directory, protocol)
        cost = {}

        def score(candidate):
            origin = ["confirmation", candidate["combination_sha256"]]
            metrics, _ = study.score(candidate, "confirmation", origin, cost)
            return metrics

        matched.matched_report.confirm(directory, protocol, score)
        matched.search.save(directory / "confirmation_cost.json", cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run", "report"), default="run",
                        help="Check local inputs, run the experiment, or export an existing run offline")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK,
                        help="Run root containing three_class/ (may be a full matched archive for report)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "pipline_result",
                        help="Directory for the four figures and two JSON files")
    args = parser.parse_args()
    os.umask(0o077)
    work_dir = args.work_dir.resolve()
    if args.stage != "report":
        os.environ.setdefault("PROMPT_SEARCH_CONTEXT_TOKENS", "8192")
        from scripts.matched_search import locked
        with locked(work_dir / "component_feedback.lock"):
            study = prepare(work_dir)
            if args.stage == "prepare":
                return
            run(study)

    from scripts.matched.feedback_results import write_results
    output = args.output_dir.resolve()
    write_results(work_dir / MODE, output)
    print(f"Figures and prompt results: {output}", flush=True)


if __name__ == "__main__":
    main()
