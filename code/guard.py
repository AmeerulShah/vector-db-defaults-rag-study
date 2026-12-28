"""Guarded vector search: repeat a search with more effort when its best match score is low. Works with any vector database client, needs no correct answers and no change to the index.

    search(query, effort) -> list of (passage id, similarity), best first; effort=None means the default of the product
    g = Guard(search)               # repeats the 10% of searches with the lowest best match score with effort 512
    hits = g(query)                 # use it in place of search(query, None)
    g.yield_                        # share of the repeated searches that found a better best match: these had missed the closest passage
    share = choose_share(search, sample_of_queries)     # sets the share from the yield, without correct answers
    m = Guard(lambda q, effort: search(q, effort or 80), share=0.05)      # the mix: somewhat more effort (here 80) for every search, and a second search for the lowest 5%
    failed = self_test(search, sample_of_queries)       # test without correct results: more effort must not find a better best match
    compare({"guard": g, "more effort": lambda q: search(q, 115)}, lambda q: search(q, 512), sample_of_queries)      # which repair leaves fewer failures? needs no correct results
    audit(search, exact, sample_of_queries)             # test with correct results: average recall, share of blind spots (closest passage not returned) and of complete misses
"""
from collections import deque
import numpy as np

EPS = 1e-6      # scores of the same passage can differ by rounding


def better(first, second):
    return bool(second) and (not first or second[0][1] > first[0][1] + EPS)


class Guard:
    def __init__(self, search, share=0.10, effort=512, window=1000, warmup=100, threshold=None):
        self.search, self.share, self.effort, self.warmup, self.threshold = search, share, effort, warmup, threshold
        self.scores = deque(maxlen=window)      # best match scores of the most recent searches
        self.searches = self.repeated = self.improved = 0

    def _limit(self):
        if self.threshold is not None:
            return self.threshold
        return float(np.quantile(self.scores, self.share)) if len(self.scores) >= self.warmup else -np.inf

    def __call__(self, query):
        hits = self.search(query, None)
        best = hits[0][1] if hits else -np.inf
        again = not hits or best < self._limit()
        self.searches += 1
        if hits:
            self.scores.append(best)
        if again:
            second = self.search(query, self.effort)
            self.repeated += 1
            self.improved += better(hits, second)
            hits = second
        return hits

    @property
    def yield_(self):
        return self.improved / self.repeated if self.repeated else 0.0


def self_test(search, queries, effort=512):
    """The queries for which a second search with more effort finds a better best match. Each of them is a proven failure of the default search. A failure is overlooked if the second search finds nothing closer either, so the share found is a lower bound."""
    return [q for q in queries if better(search(q, None), search(q, effort))]


def compare(repairs, strong, queries):
    """repairs: name -> function(query) -> hits; strong(query): a search with much more effort. Returns, for each repair, the share of the queries for which the strong search finds a better best match, so that the repair has failed.
    Choose the repair with the smallest share. A failure is overlooked if the strong search finds nothing closer either; the repeats of a guard with the same effort are the strong search itself and are never flagged. Compare repairs of the same cost, with about 1,000 queries."""
    top = [strong(q) for q in queries]
    return {name: float(np.mean([better(search(q), t) for q, t in zip(queries, top)])) for name, search in repairs.items()}


def choose_share(search, queries, effort=512, band=0.05, stop=0.10):
    """Sort a sample of queries by the best match score of the default search, repeat them band by band from the lowest score up, stop after the first band in which fewer than `stop` of the repeats found a better best match."""
    first = [search(q, None) for q in queries]
    order = np.argsort([h[0][1] if h else -np.inf for h in first], kind="stable")
    step = max(1, len(order) * band)
    for b in range(int(round(1 / band))):
        part = order[int(round(b * step)):int(round((b + 1) * step))]
        found = sum(better(first[i], search(queries[i], effort)) for i in part)
        if len(part) and found / len(part) < stop:
            return (b + 1) * band
    return 1.0


def audit(search, exact, queries):
    """exact(query) -> the truly closest passages, best first, same format as search. Returns average recall, share of blind spots (the closest passage is not returned) and of complete misses (none of them is returned)."""
    recall, blind, missed = [], [], []
    for q in queries:
        got, truth = {i for i, _ in search(q, None)}, [i for i, _ in exact(q)]
        found = [i in got for i in truth]
        recall.append(np.mean(found)); blind.append(not found[0]); missed.append(not any(found))
    return {"queries": len(recall), "average recall": float(np.mean(recall)), "blind spots": float(np.mean(blind)), "complete misses": float(np.mean(missed))}
