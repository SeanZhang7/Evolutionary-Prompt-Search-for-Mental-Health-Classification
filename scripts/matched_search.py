"""Matched 10-generation prompt search on binary and three-class DepSign."""
import argparse
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, dataclass
import fcntl
from itertools import product
import os
from pathlib import Path
import random
from statistics import fmean
import sys
from time import time_ns
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.matched import feedback, matched_report, search
from scripts.matched.protocol_paths import checkpoint_source_hashes
from scripts.matched.evaluation import Evaluation
from scripts.matched.matched_diversity import Diversity, METRICS
from scripts.matched.matched_operators import Proposer, EXCERPT_TOKENS
from scripts import component_ga, component_prompts as cp, depsign_evaluator as ev, qwen_client, run_ga

MODES = ("binary", "three_class")
SEEDS = (11, 29, 47)
POPULATION = 10
GENERATIONS = 10
# Client concurrency for each supported vLLM active-sequence limit.
CLASSIFICATION_WORKERS = {1: 2, 8: 8}


@dataclass(frozen=True)
class Arm:
    family: str
    parents: str
    survivors: str
    metric: str = ""


def design():
    arms = {}
    for family in ("instruction_ga", "component_ga"):
        for parents in ("wheel", "random", "tour"):
            arms[f"{family}_{parents}_elite"] = Arm(family, parents, "elite")
        arms[f"{family}_wheel_tournament"] = Arm(family, "wheel", "tournament")
    arms.update(de=Arm("de", "donors", "target"), independent=Arm("independent", "none", "elite"),
                instruction_feedback=Arm("instruction_feedback", "each", "elite"),
                component_feedback=Arm("component_feedback", "each", "elite"))
    for metric in METRICS:
        arms[f"component_ga_pareto_{metric}"] = Arm("component_ga", "wheel", "pareto", metric)
    return arms


ARMS = design()
SHARDS = tuple(product(MODES, ARMS, SEEDS))


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def pin(path, value):
    with locked(path.with_suffix(".lock")):
        if path.exists():
            if search.read(path) != value:
                raise ValueError(f"Frozen input differs: {path}")
        else:
            search.save(path, value)


def parent_roles(arm, parents, seed, generation):
    n = len(parents)
    draw = search.derived_seed(seed, generation, "parents")
    if arm.parents in ("wheel", "random", "tour"):
        picked = run_ga.select_parents(parents, draw, arm.parents)
        indices = {p["id"]: i for i, p in enumerate(parents)}
        return [dict(parent_a=indices[a], parent_b=indices[b]) for a, b in picked["parent_ids"]]
    if arm.parents == "each":
        return [dict(parent=i) for i in range(n)]
    if arm.parents == "none":
        return [{} for _ in parents]
    best = max(range(n), key=lambda i: (parents[i]["macro_f1"], -parents[i]["creation_order"]))
    rng = random.Random(draw)
    roles = []
    for i in range(n):
        a, b = rng.sample([k for k in range(n) if k != i], 2)
        roles.append(dict(target=i, donor_a=a, donor_b=b, best=best))
    return roles


class Study:
    def __init__(self, output, mode, max_num_seqs=1):
        self.directory = Path(output) / mode
        self.directory.mkdir(parents=True, exist_ok=True)
        self.evaluation = Evaluation(mode, 100, 300, 20261125, workers=CLASSIFICATION_WORKERS[max_num_seqs])
        e = self.evaluation
        config = search.read(ROOT / "configs/experiment_v1.json")
        fields = config["component_search"]
        limits = fields["components"]
        sources = {k: ROOT / fields["modes"][mode][f"{k}_file"] for k in cp.COMPONENTS}
        operator_paths = {k: ROOT / limits[k]["operator_prompt_file"] for k in cp.COMPONENTS}
        operators = {k: cp.load_operator(path.read_bytes()) for k, path in operator_paths.items()}
        base, entries, self.fixed = cp.load_initial({k: p.read_bytes() for k, p in sources.items()},
                                                   mode, e.tokenizer, limits)
        self.initial = [component_ga.individual(f"g0_{i+1}", {**base, "instruction": x["instruction"]},
                        self.fixed, i, generation=0, source_id=x["id"]) for i, x in enumerate(entries)]
        hashes = [c["combination_sha256"] for c in self.initial]
        if len(hashes) != POPULATION or len(set(hashes)) != POPULATION:
            raise ValueError("Expected ten distinct complete initial prompts")
        for rows in e.splits.values():
            cp.check_overlap(self.fixed, rows)
        original = [x["components"]["instruction"] for x in self.initial]
        if original != e.initial_instructions:
            raise ValueError("Instruction and component initial populations differ")
        settings = qwen_client.load_settings(config)[0]
        self.proposer = Proposer(e, self.fixed, limits, operators, settings)
        self.diversity = Diversity(self.initial, self.fixed["labels"])
        # The original template is used only to validate the split. Every search arm renders
        # the same actual template from components and immutable few-shot context.
        e.manifest.update(template="component_prompts.render_template",
                          template_sha256=ev.digest(cp.render_template(self.initial[0]["components"], self.fixed).encode()))
        args = SimpleNamespace(mode=mode, seeds=list(SEEDS), population=POPULATION, generations=GENERATIONS,
                               search_size=100, confirmation_size=300, split_seed=20261125, workers=e.workers)
        protocol = search.protocol_for(args, e, server=None)
        del protocol["protocol_hash"], protocol["server"]
        comparators = {name: ("component_ga_wheel_elite" if spec.family.startswith("component")
                              else "instruction_ga_wheel_elite") for name, spec in ARMS.items()}
        comparators["instruction_ga_wheel_elite"] = None
        comparators["component_ga_wheel_elite"] = "instruction_ga_wheel_elite"
        protocol.update(schema=2, max_num_seqs=max_num_seqs,
                        arms=list(ARMS), arm_settings={k: asdict(a) for k, a in ARMS.items()},
                        comparators=comparators, initial_combinations=hashes,
                        fixed_context_sha256=cp.fingerprint(self.fixed), excerpt_tokens=EXCERPT_TOKENS,
                        initial_selection="Ten ordered complete component prompts shared by every arm",
                        sampling="Ten proposal slots per generation. Families use their declared parent rule.",
                        duplicate_policy="Skip repeated complete combinations within one arm and seed.",
                        novelty={"k": 3, "reference": "distinct current parents plus evaluated offspring",
                                 "idf_documents": POPULATION*3, "prediction_fraction_in_mixtures": 0.5},
                        classification_receipts="ordered predictions on the frozen split")
        files = [*sources.values(), *operator_paths.values(), ROOT / "configs/experiment_v1.json",
                 ROOT / "scripts/matched_search.py",
                 *[ROOT / "scripts/matched" / f for f in ("matched_operators.py", "matched_diversity.py",
                                                       "feedback.py", "confirm.py", "matched_report.py")],
                 *[ROOT / "scripts" / f for f in ("component_ga.py", "component_prompts.py", "multiobjective.py",
                                                     "prompt_similarity.py", "run_depsign_pipeline_smoke.py")]]
        protocol["source_hashes"].update({str(p.relative_to(ROOT)): ev.digest(p.read_bytes()) for p in files})
        protocol_file = self.directory / "protocol.json"
        if protocol_file.exists():
            protocol["source_hashes"] = checkpoint_source_hashes(
                protocol["source_hashes"], search.read(protocol_file)["source_hashes"])
        protocol["protocol_hash"] = search.key(protocol)
        pin(protocol_file, protocol)
        self.protocol = protocol

    def preflight(self):
        signature = self.evaluation.preflight()
        if signature["identity"]["max_model_len"] != ev.CONTEXT_TOKENS or ev.CONTEXT_TOKENS != 8192:
            raise ValueError("The matched suite requires an 8192-token server and client")
        pin(self.directory / "service.json", signature)

    def cached(self, role, signature, origin, cost, compute):
        token = search.key([self.protocol["protocol_hash"], role, signature])
        directory = self.directory / "cache" / role
        path = directory / token[:2] / f"{token}.json"
        # Use per-key locks only on misses; buckets limit the total number of lock files.
        if not path.is_file():
            with locked(self.directory / "locks" / role / token[:2]):
                if not path.is_file():
                    try:
                        value, requests, usage = compute()
                    except Exception as error:
                        search.save(self.directory / "failures" / f"{token}-{time_ns()}.json",
                                    dict(origin=origin, role=role, error=str(error),
                                         attempted_requests=getattr(error, "classification_requests", 1)))
                        raise
                    search.save(path, dict(origin=origin, value=value, requests=requests, usage=usage))
        receipt = search.read(path)
        tally = cost.setdefault(role, Counter())
        requests = receipt["requests"]
        tally["logical_requests"] += requests
        if receipt["origin"] == origin:
            tally["actual_requests"] += requests
            for k in search.TOKEN_KEYS:
                tally[k] += receipt["usage"].get(k, 0) or 0
        else:
            tally["cached_requests"] += requests
        return receipt["value"], token

    def score(self, candidate, split, origin, cost):
        digest = cp.fingerprint({"components": candidate["components"], "fixed": self.fixed})
        if digest != candidate["combination_sha256"]:
            raise ValueError("Candidate fingerprint does not match its components and template")
        def compute():
            evaluator = copy(self.evaluation)
            evaluator.template = cp.render_template(candidate["components"], self.fixed)
            metrics = evaluator.evaluate(candidate["components"]["instruction"], split)
            feedback.check_metrics(metrics, evaluator, split)
            return metrics, metrics["classification_requests"], metrics["usage"]
        metrics, token = self.cached(split, digest, origin, cost, compute)
        feedback.check_metrics(metrics, self.evaluation, split)
        return metrics, token

    def scored(self, candidate, origin, cost):
        metrics, token = self.score(candidate, "search", origin, cost)
        return {**candidate, "status": "complete", "macro_f1": metrics["macro_f1"],
                "classification_cache_key": token, "prediction_vector": [r["prediction"] for r in metrics["predictions"]]}

    def parent_receipt(self, parent):
        token = parent["classification_cache_key"]
        return search.read(self.directory / "cache/search" / token[:2] / f"{token}.json")["value"]

    def generate(self, role, request, origin, cost):
        def compute():
            result = qwen_client.generate_once(request)
            attempts = 1
            if result["request_error"] and result["retryable"]:
                result = qwen_client.generate_once(request)
                attempts += 1
            if result["request_error"]:
                error = RuntimeError(f"Generation {role} failed: {result['request_error']}")
                error.classification_requests = attempts
                raise error
            result.pop("raw_http_response", None)
            return result, attempts, result.get("usage") or {}
        response, _ = self.cached(role, request, origin, cost, compute)
        return response


def record(study, state, survivors, generation, new_count, selection=None):
    best = max(c["macro_f1"] for c in survivors)
    state["generation_metrics"].append(dict(generation=generation, best=best,
        mean=fmean(c["macro_f1"] for c in survivors), incumbent=search.leader(state["evaluated"])["macro_f1"],
        retained=[c["id"] for c in survivors], diversity=study.diversity.describe(survivors),
        new_evaluations=new_count, selection=selection))


def evolve(study, arm_name, seed):
    arm = ARMS[arm_name]
    p = study.protocol
    path = study.directory / "arms" / arm_name / f"{seed}.json"
    with locked(path.with_suffix(".lock")):
        state = search.read(path) if path.exists() else dict(
            protocol_hash=p["protocol_hash"], mode=p["mode"], arm=arm_name, seed=seed,
            status="running", evaluated=[], generation_metrics=[], events=[], cost={})
        if (state["protocol_hash"], state["arm"], state["seed"]) != (p["protocol_hash"], arm_name, seed):
            raise ValueError(f"Checkpoint mismatch: {path}")
        if state["status"] == "complete":
            return
        cost = {role: Counter(counts) for role, counts in state["cost"].items()}
        state["cost"] = cost
        if not state["generation_metrics"]:
            founders = [study.scored(c, [arm_name, seed, 0, c["id"]], cost) for c in study.initial]
            state["evaluated"] = founders
            record(study, state, founders, 0, len(founders))
            search.save(path, state)
        by_id = {c["id"]: c for c in state["evaluated"]}
        seen = {c["combination_sha256"] for c in state["evaluated"]}
        for g in range(len(state["generation_metrics"]), p["generations"]+1):
            parents = [by_id[i] for i in state["generation_metrics"][-1]["retained"]]
            roles = parent_roles(arm, parents, seed, g)
            children, replacements = [], list(parents)
            for slot, sources in enumerate(roles):
                ident = f"g{g}_{slot+1}"
                origin = [arm_name, seed, g, ident]
                def send(role, request):
                    return study.generate(role, request, origin, cost)
                components, audit = study.proposer.propose(arm.family, parents, sources, seed, g, slot,
                                                            study.parent_receipt, send)
                event = {"generation": g, "id": ident, **audit}
                if components is None:
                    event["status"] = "invalid"
                else:
                    candidate = component_ga.individual(ident, components, study.fixed, g*len(parents)+slot,
                                                        generation=g, parent_roles=audit["parent_roles"])
                    digest = candidate["combination_sha256"]
                    if digest in seen:
                        event["status"] = "duplicate"
                    else:
                        child = study.scored(candidate, origin, cost)
                        seen.add(digest)
                        by_id[ident] = child
                        children.append(child)
                        if arm.survivors == "target" and child["macro_f1"] > parents[slot]["macro_f1"]:
                            replacements[slot] = child
                        event.update(status="evaluated", macro_f1=child["macro_f1"])
                state["events"].append(event)
            pool = parents + children
            selection = None
            if arm.survivors == "pareto":
                survivors, selection = study.diversity.select(pool, len(parents), arm.metric)
            elif arm.survivors == "target":
                survivors = replacements
            else:
                method = "mu_plus_lambda_top_mu" if arm.survivors == "elite" else "mu_plus_lambda_tournament"
                survivors = run_ga.select_survivors(pool, len(parents), mode=method,
                                                    seed=search.derived_seed(seed, g, "survivors"))
            state["evaluated"].extend(children)
            record(study, state, survivors, g, len(children), selection)
            if g == p["generations"]:
                state["status"] = "complete"
            search.save(path, state)
            print(f"{p['mode']} {arm_name} seed={seed} G{g}: best={state['generation_metrics'][-1]['best']:.4f}, "
                  f"new={len(children)}/{len(parents)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "pending", "search", "freeze", "confirm", "report"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-num-seqs", type=int, choices=tuple(CLASSIFICATION_WORKERS), default=1,
                        help="vLLM active-sequence limit for search and confirmation (1 or 8)")
    parser.add_argument("--index", type=int, choices=range(len(SHARDS)), metavar="0..113")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    selectors = (args.mode, args.arm, args.seed)
    if args.stage == "search":
        if args.index is not None and any(v is not None for v in selectors):
            parser.error("Pass an index or a mode/arm/seed triple")
        if args.index is None and any(v is None for v in selectors):
            parser.error("Search requires --index or --mode, --arm and --seed")
    elif args.index is not None or any(v is not None for v in selectors):
        parser.error("Selectors apply only to search")
    os.umask(0o077)
    output = args.output.resolve()
    if args.stage == "pending":
        missing = []
        protocols = {mode: search.read(output / mode / "protocol.json") for mode in MODES}
        for mode, protocol in protocols.items():
            if protocol.get("max_num_seqs", 1) != args.max_num_seqs:
                raise ValueError(f"Requested --max-num-seqs differs from the frozen {mode} protocol")
        for i, (mode, arm, seed) in enumerate(SHARDS):
            path = output / mode / "arms" / arm / f"{seed}.json"
            state = search.read(path) if path.is_file() else {}
            if state.get("protocol_hash") not in (None, protocols[mode]["protocol_hash"]):
                raise ValueError(f"Mismatched checkpoint: {path}")
            if state.get("status") != "complete":
                missing.append(str(i))
        print(",".join(missing))
        return
    ev.BASE_URL = os.environ.get("PROMPT_SEARCH_BASE_URL", ev.BASE_URL)
    if args.stage == "search":
        mode, arm, seed = SHARDS[args.index] if args.index is not None else selectors
        study = Study(output, mode, args.max_num_seqs)
        study.preflight()
        evolve(study, arm, seed)
        return
    if args.stage == "report":
        print(matched_report.report(output))
        return
    studies = [Study(output, mode, args.max_num_seqs) for mode in MODES]
    for split in ("search", "confirmation"):
        if studies[0].protocol["manifest"][split]["ids"] != studies[1].protocol["manifest"][split]["ids"]:
            raise ValueError(f"Binary and three-class {split} post IDs differ")
    if args.stage == "prepare":
        for study in studies:
            evl = study.evaluation
            for c in study.initial:
                for rows in evl.splits.values():
                    ev.prepare_candidate(c["components"]["instruction"], rows, evl.tokenizer,
                                         task_template=cp.render_template(c["components"], study.fixed),
                                         label_mode=evl.label_mode)
        print(f"{len(SHARDS)} shards. Both protocols, G0 and 100/300 splits checked.")
        return
    with locked(output / "finalization.lock"):
        for study in studies:
            matched_report.freeze(study.directory, study.protocol)
        if args.stage == "confirm":
            for study in studies:
                study.preflight()
                cost = {}
                def score_winner(c):
                    origin = ["confirmation", c["combination_sha256"]]
                    return study.score(c, "confirmation", origin, cost)[0]
                matched_report.confirm(study.directory, study.protocol, score_winner)
                search.save(study.directory / "confirmation_cost.json", cost)


if __name__ == "__main__":
    main()
