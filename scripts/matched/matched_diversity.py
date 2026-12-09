"""Diversity objectives for survivor selection on a scored parent–offspring pool."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, pairwise
from math import fsum, isinf, log, sqrt
import re
from statistics import fmean

from sacrebleu.metrics import BLEU
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts import component_prompts as cp, multiobjective
from scripts.prompt_similarity import BLEU_PARAMETERS, TFIDF_PARAMETERS


BASE_METRICS = ("tfidf", "bleu", "prediction", "jaccard")
METRICS = BASE_METRICS + ("prediction_tfidf", "prediction_bleu", "prediction_jaccard")
PREDICTION_WEIGHT = 0.5
NEIGHBORS = 3


def prediction_distance(left, right):
    if not left:
        raise ValueError("A prediction distance requires at least one search post")
    return sum(a != b and a != "INVALID" and b != "INVALID"
               for a, b in zip(left, right, strict=True)) / len(left)


def word_ngrams(text):
    words = re.findall(r"\w+", text.casefold())
    return set(pairwise(words)) | {(word,) for word in words}


class Diversity:
    """Freeze IDF at G0; compute distances using only editable component text and search predictions."""

    def __init__(self, initial, labels):
        self.labels = tuple(labels)
        if not initial:
            raise ValueError("The initial population is empty")
        self.analyze = TfidfVectorizer(**TFIDF_PARAMETERS).build_analyzer()
        self.bleu = BLEU(**BLEU_PARAMETERS)
        # All G0 fields share one IDF table. Keep repeated fields as separate documents.
        # Future terms use the same smoothed IDF formula at df=0; they remain distinguishable.
        n = len(initial) * len(cp.COMPONENTS)
        self.unseen_idf = 1.0 + log(1 + n)
        document_frequency = Counter()
        for name in cp.COMPONENTS:
            for item in initial:
                terms = self.analyze(cp.component_text(name, item["components"][name], self.labels))
                document_frequency.update(set(terms))
        self.idf = {term: 1.0 + log((1 + n) / (1 + df)) for term, df in document_frequency.items()}
        self.vector = lru_cache(maxsize=2048)(self._tfidf_vector)
        self.text_distance = lru_cache(maxsize=8192)(self._text_distance)

    def _tfidf_vector(self, text):
        counts = Counter(self.analyze(text))
        weighted = {term: tf * self.idf.get(term, self.unseen_idf) for term, tf in counts.items()}
        norm = sqrt(fsum(value * value for value in weighted.values()))
        return {term: value / norm for term, value in weighted.items()} if norm else {}

    def _text_distance(self, metric, a, b):
        if a == b:
            return 0.0
        if metric == "tfidf":
            x, y = self.vector(a), self.vector(b)
            if not x and not y:
                return 0.0
            similarity = fsum(value * y.get(term, 0.0) for term, value in x.items())
            return max(0.0, 1.0 - similarity)
        if metric == "bleu":
            forward = self.bleu.sentence_score(a, [b]).score
            backward = self.bleu.sentence_score(b, [a]).score
            return max(0.0, 1.0 - (forward + backward) / 200.0)
        x, y = word_ngrams(a), word_ngrams(b)
        return len(x ^ y) / max(1, len(x | y))

    def _distance(self, a, b, metric):
        if metric == "prediction":
            return prediction_distance(a["prediction_vector"], b["prediction_vector"])
        text_metric = metric.removeprefix("prediction_")
        fields = []
        for name in cp.COMPONENTS:
            left = cp.component_text(name, a["components"][name], self.labels)
            right = cp.component_text(name, b["components"][name], self.labels)
            fields.append(self.text_distance(text_metric, *sorted((left, right))))
        distance = fmean(fields)
        if metric == text_metric:
            return distance
        disagreement = prediction_distance(a["prediction_vector"], b["prediction_vector"])
        return PREDICTION_WEIGHT * disagreement + (1 - PREDICTION_WEIGHT) * distance

    def describe(self, survivors):
        """Average each primitive distance over all unordered pairs of survivors."""
        pairs = list(combinations(survivors, 2))
        return {metric: fmean(self._distance(a, b, metric) for a, b in pairs) if pairs else 0.0
                for metric in BASE_METRICS}

    def select(self, pool, n, metric):
        """Maximize Macro-F1 and mean distance to up to three nearest other members of this pool."""
        if metric not in METRICS:
            raise ValueError(f"Unknown diversity metric: {metric}")
        if type(n) is not int or not 1 <= n <= len(pool):
            raise ValueError("Survivor count must be between 1 and the pool size")
        neighborhoods = [[] for _ in pool]
        for i, j in combinations(range(len(pool)), 2):
            distance = self._distance(pool[i], pool[j], metric)
            neighborhoods[i].append((distance, j))
            neighborhoods[j].append((distance, i))
        k = min(NEIGHBORS, len(pool) - 1)
        scored, nearest_ids = [], []
        for item, neighbors in zip(pool, neighborhoods, strict=True):
            neighbors.sort(key=lambda pair: (pair[0], pool[pair[1]]["creation_order"]))
            nearest = neighbors[:k]
            novelty = fmean(distance for distance, _ in nearest) if nearest else 0.0
            nearest_ids.append([pool[j]["id"] for _, j in nearest])
            scored.append({"id": item["id"], "creation_order": item["creation_order"],
                           "fitness": {"macro_f1": item["macro_f1"], "novelty": novelty}})
        fronts, ranks, crowding = multiobjective.rank_and_crowding(scored, ("macro_f1", "novelty"))
        chosen = multiobjective.survivor_indices(scored, n, fronts, crowding)
        survivors = [pool[i] for i in chosen]
        candidates = []
        for i, item in enumerate(scored):
            boundary = isinf(crowding[i])
            candidates.append({"id": item["id"], **item["fitness"], "nearest_ids": nearest_ids[i],
                               "rank": ranks[i], "crowding": None if boundary else crowding[i],
                               "boundary": boundary})
        return survivors, {"metric": metric, "k": k, "candidates": candidates,
                           "fronts": [[pool[i]["id"] for i in front] for front in fronts],
                           "selected": [item["id"] for item in survivors]}
