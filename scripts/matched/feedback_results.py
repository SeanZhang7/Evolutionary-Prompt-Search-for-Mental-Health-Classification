"""Export the three-seed, three-class component-feedback results from frozen receipts."""

from collections import Counter
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from scripts import component_prompts as cp, depsign_evaluator as ev
from . import confirm, matched_report, search
from .matched_diversity import Diversity


ARM = "component_feedback"
MODE = "three_class"
SEEDS = (11, 29, 47)
LABELS = tuple(ev.task_spec(MODE)["labels"])
ROOT = Path(__file__).resolve().parents[2]


def _seed_curve(state, protocol, founders):
    definitions = founders[0]["components"]["label_definition"]
    if any(c["components"]["label_definition"] != definitions for c in founders):
        raise ValueError("The ten founders must share the same original label definitions")
    distance = Diversity(founders, LABELS).text_distance
    points = []
    for row in matched_report._points(state, protocol):
        generation = row["generation"]
        winner = confirm.pick([c for c in state["evaluated"] if c["generation"] <= generation])
        evolved = winner["components"]["label_definition"]
        points.append({
            "generation": generation,
            "best_macro_f1": row["best"],
            "mean_macro_f1": row["mean"],
            "incumbent_id": winner["id"],
            "label_similarity": {k: 1.0 - distance("tfidf", definitions[k], evolved[k]) for k in LABELS},
        })
    return points


def _mean_curves(runs):
    averaged = []
    for points in zip(*(r["generations"] for r in runs), strict=True):
        averaged.append({
            "generation": points[0]["generation"],
            "best_macro_f1": fmean(p["best_macro_f1"] for p in points),
            "mean_macro_f1": fmean(p["mean_macro_f1"] for p in points),
            "label_similarity": {k: fmean(p["label_similarity"][k] for p in points) for k in LABELS},
        })
    return averaged


def _confirmation_receipt(directory, protocol, digest):
    token = search.key([protocol["protocol_hash"], "confirmation", digest])
    receipt = search.read(directory / "cache" / "confirmation" / token[:2] / f"{token}.json")
    value = receipt["value"]
    rows = value["predictions"]
    split = protocol["manifest"]["confirmation"]
    gold = [r["gold"] for r in rows]
    if (receipt["requests"] != 300 or value["classification_requests"] != 300
            or value["request_error_count"] or value["n"] != 300
            or [r["PID"] for r in rows] != split["ids"]
            or Counter(gold) != split["class_counts"] or any(label not in LABELS for label in gold)
            or any(r["prediction"] not in (*LABELS, "INVALID") or r.get("request_error") for r in rows)):
        raise ValueError(f"Confirmation receipt differs from the frozen 300 posts: {token}")
    metrics = ev.calculate_metrics(rows, MODE)
    for key in ("macro_f1", "per_class", "confusion_matrix", "invalid_output_count"):
        if metrics[key] != value[key]:
            raise ValueError(f"Confirmation {key} disagrees with predictions: {token}")
    return metrics, gold


def _fixed_context(protocol):
    paths = search.read(ROOT / "configs/experiment_v1.json")["component_search"]["modes"][MODE]
    task = search.read(ROOT / paths["task_definition_file"])
    labels = search.read(ROOT / paths["label_definition_file"])
    fixed = {
        "label_mode": MODE, "labels": list(LABELS), "required_output": task["required_output"],
        "few_shot_intro": labels["few_shot_intro"], "examples": labels["examples"],
        "examples_sha256": labels["examples_sha256"],
    }
    if cp.fingerprint(fixed) != protocol["fixed_context_sha256"]:
        raise ValueError("The fixed examples or output contract differ from the archived experiment")
    return fixed


def _check_protocol(protocol):
    if (protocol["task"] != "depsign" or protocol["mode"] != MODE or ARM not in protocol["arms"]
            or tuple(protocol["seeds"]) != SEEDS or protocol["generations"] != 10
            or protocol["population"] != 10 or protocol["search_size"] != 100 or protocol["confirmation_size"] != 300):
        raise ValueError("Expected three-class DepSign component feedback with seeds 11, 29, 47 and ten generations")
    if search.key({k: v for k, v in protocol.items() if k != "protocol_hash"}) != protocol["protocol_hash"]:
        raise ValueError("The frozen protocol checksum has changed")
    search_ids = set(protocol["manifest"]["search"]["ids"])
    confirmation_ids = set(protocol["manifest"]["confirmation"]["ids"])
    if len(search_ids) != 100 or len(confirmation_ids) != 300 or search_ids & confirmation_ids:
        raise ValueError("Expected disjoint sets of 100 search posts and 300 confirmation posts")


def write_results(mode_dir, output):
    """Export four figures and two JSON files for completed component-feedback trajectories."""
    from .feedback_figures import write_figures

    directory, output = Path(mode_dir), Path(output)
    protocol = search.read(directory / "protocol.json")
    _check_protocol(protocol)
    fixed = _fixed_context(protocol)
    roster = search.read(directory / "confirmation_winners.json")
    if roster["protocol_hash"] != protocol["protocol_hash"] or roster["mode"] != MODE:
        raise ValueError("Confirmation winners belong to a different protocol")
    records = [r for r in roster["winner_records"] if r["arm"] in ("G0", ARM)]
    frozen = {(r["seed"], r["arm"]): r for r in records}
    if len(frozen) != len(records) or set(frozen) != {(s, a) for s in SEEDS for a in ("G0", ARM)}:
        raise ValueError("Expected one frozen G0 and one feedback winner per seed")

    confirmations = {}
    runs = []
    initial_scores = None
    gold = None
    for seed in SEEDS:
        state = matched_report._state(directory, protocol, ARM, seed)
        candidates = state["evaluated"]
        founders = sorted((c for c in candidates if c["generation"] == 0), key=lambda c: c["creation_order"])
        if [c["combination_sha256"] for c in founders] != protocol["initial_combinations"]:
            raise ValueError(f"The initial prompts differ from the frozen population for seed {seed}")
        scores = [c["macro_f1"] for c in founders]
        if initial_scores is not None and scores != initial_scores:
            raise ValueError("The three seeds have different initial scores")
        initial_scores = scores
        points = _seed_curve(state, protocol, founders)
        for arm, pool in (("G0", founders), (ARM, candidates)):
            champion = confirm.pick(pool)
            if matched_report._record(arm, seed, champion) != frozen[seed, arm]:
                raise ValueError(f"The frozen {arm} winner differs from the search winner for seed {seed}")
            digest = champion["combination_sha256"]
            if cp.fingerprint({"components": champion["components"], "fixed": fixed}) != digest:
                raise ValueError("Frozen winner text disagrees with its fingerprint")
            if digest not in confirmations:
                metrics, labels = _confirmation_receipt(directory, protocol, digest)
                if gold is not None and gold != labels:
                    raise ValueError("Gold labels differ across confirmation receipts")
                gold = labels
                confirmations[digest] = metrics
        winner = frozen[seed, ARM]
        runs.append({
            "seed": seed, "winner": winner, "generations": points,
            "confirmation": confirmations[winner["combination_sha256"]],
        })

    initial = frozen[SEEDS[0], "G0"]
    initial_metrics = confirmations[initial["combination_sha256"]]
    averaged = _mean_curves(runs)
    best = min(runs, key=lambda r: (-r["winner"]["macro_f1"], r["seed"]))
    chosen = best["winner"]
    template = cp.render_template(chosen["components"], fixed).replace("{{INSTRUCTION}}", chosen["components"]["instruction"])
    prompt = {
        "task": "depsign", "label_mode": MODE, "method": ARM, "seed": best["seed"],
        "id": chosen["id"], "generation": chosen["generation"], "combination_sha256": chosen["combination_sha256"],
        "selection": "Highest search macro-F1 across three seed winners; lowest seed wins an exact tie.",
        "search_macro_f1": chosen["macro_f1"], "confirmation_macro_f1": best["confirmation"]["macro_f1"],
        "components": chosen["components"], "fixed_context": fixed, "template": template,
    }
    summary = {
        "task": "depsign", "label_mode": MODE, "method": ARM, "seeds": list(SEEDS),
        "source_run": directory.parent.name, "protocol_hash": protocol["protocol_hash"],
        "search_posts": 100, "confirmation_posts": 300, "scope": protocol["manifest"]["scope"],
        "population": protocol["population"], "generations_after_initialization": protocol["generations"],
        "selection": roster["selection"],
        "similarity": "Word unigram/bigram TF-IDF cosine for each incumbent label definition against its G0 wording. "
                      "IDF uses the 30 editable G0 component documents; comparisons exclude labels and fixed examples.",
        "initial": {"winner": initial, "confirmation": initial_metrics},
        "selected_winner": {"seed": best["seed"], "id": chosen["id"]}, "runs": runs, "generations": averaged,
        "mean_winner_confirmation_macro_f1": fmean(r["confirmation"]["macro_f1"] for r in runs),
        "mean_winner_confirmation_class_f1": {
            label: fmean(r["confirmation"]["per_class"][label]["f1"] for r in runs) for label in LABELS},
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        write_figures(staging, averaged, initial_metrics, {r["seed"]: r["confirmation"] for r in runs})
        search.save(staging / "best_prompt.json", prompt)
        search.save(staging / "summary.json", summary)
        for name in ("evolution_f1.png", "initial_vs_best_f1.png", "confusion_matrix.png", "similarity_curve.png",
                     "best_prompt.json", "summary.json"):
            (staging / name).replace(output / name)
    return summary
