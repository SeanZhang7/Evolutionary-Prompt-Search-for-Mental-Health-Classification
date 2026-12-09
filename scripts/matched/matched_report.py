"""Freeze matched search winners, compare them on development posts, and plot observed trajectories."""

from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np

if __package__:
    from . import confirm as paired
else:
    import confirm as paired


METRICS = ("tfidf", "bleu", "prediction", "jaccard")
METRIC_LABELS = ("TF-IDF", "BLEU", "Prediction disagreement", "Jaccard")
MEAN_SEED = "mean_over_observed_seeds"


def _state(directory, protocol, arm, seed):
    path = directory / "arms" / arm / f"{seed}.json"
    state = paired.read(path)
    if (state["status"] != "complete" or state["arm"] != arm or state["seed"] != seed
            or state["mode"] != protocol["mode"] or state["protocol_hash"] != protocol["protocol_hash"]
            or [g["generation"] for g in state["generation_metrics"]] != list(range(protocol["generations"] + 1))):
        raise ValueError(f"Trajectory is incomplete or differs from the protocol: {path}")
    return state


def _points(state, protocol):
    """Recompute and validate survivor scores from local candidate IDs for this arm and seed."""
    individuals = state["evaluated"]
    by_id = {c["id"]: c for c in individuals}
    if (len(by_id) != len(individuals) or len({c["creation_order"] for c in individuals}) != len(individuals)
            or any(not 0 <= c["macro_f1"] <= 1 or not 0 <= c["generation"] <= protocol["generations"]
                   for c in individuals)):
        raise ValueError("Invalid evaluated candidate archive")
    population = protocol["population"]
    births = Counter(c["generation"] for c in individuals)
    if births[0] != population:
        raise ValueError("Initial population size differs from protocol")
    outcomes = defaultdict(Counter)
    for event in state["events"]:
        outcomes[event["generation"]][event["status"]] += 1
    expected_generations = set(range(1, protocol["generations"] + 1))
    if set(outcomes) != expected_generations or any(
        sum(counts.values()) != population or set(counts) - {"evaluated", "invalid", "duplicate"}
        or counts["evaluated"] != births[g] for g, counts in outcomes.items()
    ):
        raise ValueError("Proposal event counts differ from the declared budget or candidate archive")
    previous = set()
    incumbent = 0.
    for row in state["generation_metrics"]:
        g = row["generation"]
        created = {key for key, c in by_id.items() if c["generation"] == g}
        survivors = set(row["retained"])
        if (len(survivors) != population or len(row["retained"]) != population
                or not survivors <= previous | created or (g and births[g] != row["new_evaluations"])):
            raise ValueError(f"Invalid survivor membership or offspring count at generation {g}")
        previous = survivors
        incumbent = max(incumbent, max((by_id[i]["macro_f1"] for i in created), default=0.))
        values = [by_id[i]["macro_f1"] for i in row["retained"]]
        if (any(not isclose(row[name], ref, rel_tol=0., abs_tol=1e-12)
                for name, ref in (("best", max(values)), ("mean", fmean(values)), ("incumbent", incumbent)))
                or any(not 0 <= row["diversity"][k] <= 1 for k in METRICS)):
            raise ValueError(f"Invalid fitness or diversity metrics at generation {g}")
        point = {k: row[k] for k in ("generation", "best", "mean", "incumbent", "diversity", "new_evaluations")}
        point["proposal_outcomes"] = dict(outcomes[g])
        yield point


def _record(arm, seed, c):
    return {"arm": arm, "seed": seed, **{k: c[k] for k in
            ("id", "generation", "creation_order", "macro_f1", "components", "combination_sha256")}}


def freeze(mode_dir, protocol):
    """Freeze a task's roster once every declared arm and seed completed the common horizon."""
    directory = Path(mode_dir)
    initial = None
    records = []
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            state = _state(directory, protocol, arm, seed)
            list(_points(state, protocol))
            candidates = state["evaluated"]
            founders = sorted((c for c in candidates if c["generation"] == 0), key=lambda c: c["creation_order"])
            signature = [(c["combination_sha256"], c["components"], c["macro_f1"]) for c in founders]
            if initial is None:
                initial = signature
            if len({s[0] for s in signature}) != protocol["population"] or signature != initial:
                raise ValueError(f"Different initial prompts or scores for {arm}/{seed}")
            if arm == protocol["arms"][0]:
                records.append(_record("G0", seed, paired.pick(founders)))
            records.append(_record(arm, seed, paired.pick(candidates)))
    if not records:
        raise ValueError("No predeclared arms or seeds")
    roster = {"mode": protocol["mode"], "protocol_hash": protocol["protocol_hash"],
              "selection": "Highest search macro-F1 across G0 through the final generation, earliest creation order on ties.",
              "winner_records": records}
    path = directory / "confirmation_winners.json"
    if path.exists():
        if paired.read(path) != roster:
            raise ValueError(f"Frozen winner roster disagrees with the search: {path}")
    else:
        paired.save(path, roster)
    return roster


def _comparisons(protocol, scores, replicates):
    contrasts = []
    for arm in protocol["arms"]:
        reference = protocol["comparators"].get(arm)
        baselines = ["G0"] + ([reference] if reference and reference not in (arm, "G0") else [])
        for baseline in baselines:
            observed, diffs = [], []
            for seed in protocol["seeds"]:
                key, score = scores[seed, arm]
                ref_key, ref_score = scores[seed, baseline]
                observed.append(score - ref_score)
                diffs.append(replicates[key] - replicates[ref_key])
            # Each bootstrap replicate uses the same posts for every seed and method.
            rows = zip([*protocol["seeds"], MEAN_SEED], [*observed, fmean(observed)],
                       [*diffs, np.mean(diffs, axis=0)])
            for seed, delta, resampled in rows:
                contrasts.append({"arm": arm, "baseline": baseline, "seed": seed, "delta": delta,
                                  "paired_95pct_interval": np.quantile(resampled, [.025, .975]).tolist()})
    return contrasts


def confirm(mode_dir, protocol, score_func):
    """Score each distinct frozen complete prompt once. The caller owns persistent score receipts and locking."""
    directory = Path(mode_dir)
    if not (directory / "confirmation_winners.json").is_file():
        raise ValueError("Freeze all trajectories before starting confirmation")
    roster = freeze(directory, protocol)
    ids = protocol["manifest"]["confirmation"]["ids"]
    labels = paired.ev.task_spec(protocol["mode"])["labels"]
    codes = {v: k for k, v in enumerate([*labels, "INVALID"])}
    scores, summaries, draws_by_prompt = {}, {}, {}
    components_by_digest = {}
    results = []
    rng = np.random.default_rng(paired.BOOTSTRAP_SEED)
    gold, draws = None, None
    for item in roster["winner_records"]:
        key = item["combination_sha256"]
        if key in summaries and components_by_digest[key] != item["components"]:
            raise ValueError("A frozen digest refers to two different complete prompts")
        if key not in summaries:
            metrics = score_func(item)
            records = metrics["predictions"]
            if ([r["PID"] for r in records] != ids or not records or len(set(ids)) != len(ids)
                    or metrics.get("request_error_count", 0) or any(r.get("request_error") for r in records)):
                raise ValueError("Confirmation predictions have errors or differ from the frozen post order")
            checked = paired.ev.calculate_metrics(records, protocol["mode"])
            if not isclose(checked["macro_f1"], metrics["macro_f1"], abs_tol=1e-12, rel_tol=0.):
                raise ValueError("Reported confirmation macro-F1 disagrees with its predictions")
            observed = np.array([codes[r["gold"]] for r in records])
            if gold is None:
                gold = observed
                groups = [np.flatnonzero(gold == i) for i in range(len(labels))]
                draws = np.concatenate([rng.choice(g, size=(paired.BOOTSTRAP_REPLICATES, len(g)))
                                        for g in groups if len(g)], axis=1)
            elif not np.array_equal(gold, observed):
                raise ValueError("Gold labels differ across frozen prompts")
            predictions = [codes[r["prediction"]] for r in records]
            draws_by_prompt[key] = paired.bootstrap_scores(gold, predictions, draws, range(len(labels)))
            summaries[key] = {k: checked[k] for k in ("macro_f1", "per_class", "invalid_output_count", "n")}
            components_by_digest[key] = item["components"]
        s = summaries[key]
        scores[item["seed"], item["arm"]] = (key, s["macro_f1"])
        results.append({"seed": item["seed"], "arm": item["arm"], "candidate": item["id"],
                        "generation": item["generation"], "combination_sha256": key,
                        "search_f1": item["macro_f1"], "confirmation_f1": s["macro_f1"],
                        "per_class": s["per_class"], "invalid_count": s["invalid_output_count"], "n": s["n"]})
    result = {"status": "complete", "mode": protocol["mode"], "protocol_hash": protocol["protocol_hash"],
              "unique_prompts": len(summaries), "winner_slots": len(results), "results": results,
              "scope": protocol["manifest"]["scope"],
              "contrasts": _comparisons(protocol, scores, draws_by_prompt),
              "bootstrap": {"replicates": paired.BOOTSTRAP_REPLICATES, "seed": paired.BOOTSTRAP_SEED,
                            "interval": "Paired 95% percentile interval; posts resampled within class, identical draws across methods and seeds. Conditional on observed seeds and class counts; descriptive."}}
    paired.save(directory / "confirmation.json", result)
    return result


def _plateau(points):
    if len(points) <= 10:
        return {"observed": None, "reason": "The run has fewer than ten evolved generations."}
    window = points[7:11]
    spans = {k: max(row[k] for row in window) - min(row[k] for row in window) for k in ("best", "mean")}
    fresh = all(row["new_evaluations"] > 0 for row in window[1:])
    return {"observed": fresh and max(spans.values()) <= .005 + 1e-12,
            "range_G7_G10": spans, "new_evaluation_each_G8_G9_G10": fresh}


def _plot_seed_curves(arm, runs, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(13, 2.5 * len(runs) + .65), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(runs), 3, squeeze=False, sharex=True, sharey="col")
    fig.suptitle(arm.replace("_", " "))
    for (seed, entry), row in zip(runs.items(), axes, strict=True):
        points = entry["points"]
        x = [p["generation"] for p in points]
        for name, style in (("mean", "-"), ("best", "--"), ("incumbent", ":")):
            row[0].plot(x, [p[name] for p in points], linestyle=style, label=name)
        for metric, label in zip(METRICS, METRIC_LABELS, strict=True):
            row[1].plot(x, [p["diversity"][metric] for p in points], label=label)
        row[2].bar(x[1:], [p["new_evaluations"] for p in points[1:]], color="#407b88")
        row[0].set_ylabel(f"Seed {seed}")
        row[2].yaxis.set_major_locator(MaxNLocator(integer=True))
        for ax in row:
            ax.grid(True, alpha=.18)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for axis, title in zip(axes[0], ("Search Macro-F1", "Retained population diversity", "New scored children"), strict=True):
        axis.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("Generation")
    for ax in axes[0][:2]:
        ax.legend(fontsize=7)
    fig.savefig(output, dpi=150)


def report(root):
    """Produce per-task machine-readable results, per-seed curves, and an overall comparison table."""
    root = Path(root)
    overview = ["# Matched DepSign search results", "",
                "Confirmation uses frozen winners and G0 on separate development posts. "
                "Comparisons pair the same posts and search seeds. Fitness and diversity curves describe the search set.", ""]
    for mode in ("binary", "three_class"):
        directory = root / mode
        protocol = paired.read(directory / "protocol.json")
        roster = freeze(directory, protocol)
        validation = paired.read(directory / "confirmation.json")
        expected = {(i["arm"], i["seed"], i["combination_sha256"]) for i in roster["winner_records"]}
        actual = {(i["arm"], i["seed"], i["combination_sha256"]) for i in validation["results"]}
        if (validation["status"] != "complete" or validation["mode"] != mode or protocol["mode"] != mode
                or validation["protocol_hash"] != protocol["protocol_hash"] or expected != actual
                or len(validation["results"]) != len(expected)):
            raise ValueError(f"Incomplete or mismatched confirmation for {mode}")
        plots = directory / "plots"
        plots.mkdir(exist_ok=True)
        means = {(c["arm"], c["baseline"]): c for c in validation["contrasts"] if c["seed"] == MEAN_SEED}
        scores = {(r["arm"], r["seed"]): r["confirmation_f1"] for r in validation["results"]}
        initial = fmean(scores["G0", s] for s in protocol["seeds"])
        overview.extend([f"## {mode.replace('_', ' ').title()}", "",
                         f"G0 confirmation Macro-F1 was {initial:.4f}. Values below are means across the observed seeds.", "",
                         "| Method and curves | Final search best / mean | Confirmation | Change from G0 [95% CI] | Matched reference | Difference [95% CI] | G7–G10 plateaus |",
                         "|---|---:|---:|---:|---|---:|---:|"])
        trajectories = {}
        for arm in protocol["arms"]:
            runs = {}
            for seed in protocol["seeds"]:
                state = _state(directory, protocol, arm, seed)
                points = list(_points(state, protocol))
                runs[seed] = {"points": points, "late_plateau": _plateau(points), "cost": state["cost"],
                              "proposal_outcomes": dict(Counter(e["status"] for e in state["events"]))}
            trajectories[arm] = runs
            _plot_seed_curves(arm, runs, plots / f"{arm}.png")
            baseline = protocol["comparators"].get(arm)
            intervals = []
            for ref in ("G0", baseline):
                interval = means.get((arm, ref))
                if interval:
                    low, high = interval["paired_95pct_interval"]
                    intervals.append(f"{interval['delta']:+.4f} [{low:+.4f}, {high:+.4f}]")
                else:
                    intervals.append("—")
            last = [run["points"][-1] for run in runs.values()]
            assessed = [run["late_plateau"]["observed"] for run in runs.values() if run["late_plateau"]["observed"] is not None]
            plateau = f"{sum(assessed)}/{len(assessed)}" if assessed else "—"
            overview.append(f"| [{arm}]({mode}/plots/{arm}.png) | {fmean(p['best'] for p in last):.4f} / {fmean(p['mean'] for p in last):.4f} "
                            f"| {fmean(scores[arm, s] for s in protocol['seeds']):.4f} | {intervals[0]} | {baseline or '—'} | {intervals[1]} | {plateau} |")
        paired.save(directory / "curves.json", {"protocol_hash": protocol["protocol_hash"], "mode": mode,
                    "plateau_definition": "Retained best and mean each span at most 0.005 over G7–G10 with new scored children in G8, G9 and G10.",
                    "trajectories": trajectories})
        overview.extend(["", f"[Per-seed search curves and costs]({mode}/curves.json) · [Paired confirmation results]({mode}/confirmation.json)", ""])
    with NamedTemporaryFile("w", dir=root, delete=False, encoding="utf-8") as file:
        file.write("\n".join(overview) + "\n")
        temp = Path(file.name)
    temp.replace(root / "results.md")
    return root / "results.md"
