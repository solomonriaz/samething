"""Made-up shops with known right answers: how many products are found, and is the program right about
how sure it is? Compared with simpler ways. Writes results.json."""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from samething import FIELDS, _Compare, _Pairs, assign, match, read
from shops import two_shops


def rates(found, truth):
    right = len(found & truth)
    return right, len(found), len(truth)


def simple_ways(a, b, truth):
    """Three other ways. The last two are allowed to look at the right answers."""
    left, right = [read(r) for r in a], [read(r) for r in b]
    place = {(r.words, r.numbers): j for j, r in enumerate(right)}
    same = {(i, place[r.words, r.numbers]) for i, r in enumerate(left) if (r.words, r.numbers) in place}  # fmt: skip
    compare = _Compare(left, right)
    pairs = _Pairs(left, right, compare)
    names = list(zip(pairs.left.tolist(), pairs.right.tolist()))

    def total(record):
        return sum(compare.weight[w] for w in record.words | record.numbers)

    alike = {(i, j): s / max(total(left[i]) + total(right[j]) - s, 1e-9) for (i, j), s in zip(names, pairs.score)}  # fmt: skip
    chosen = assign(alike)
    limits = [{p for p in chosen if alike[p] >= limit} for limit in np.arange(0.05, 1, 0.025)]
    best = max(limits, key=lambda found: 2 * len(found & truth) / (len(found) + len(truth)))
    # Every field on its own: how much more common is this level among the true pairs?
    is_true = np.array([p in truth for p in names])
    score = np.full(len(names), np.log2(is_true.mean() / (1 - is_true.mean())))
    for f, levels in enumerate(FIELDS.values()):
        known = pairs.levels[:, f] >= 0
        shares = [np.bincount(pairs.levels[known & kind, f], minlength=len(levels)) + 0.5 for kind in (is_true, ~is_true)]  # fmt: skip
        bits = np.log2(shares[0] / shares[0].sum()) - np.log2(shares[1] / shares[1].sum())
        score[known] += bits[pairs.levels[known, f]]
    return {"the same words": same, "one limit for shared words, chosen with the answers": best, "every clue on its own, weights from the answers": set(assign(dict(zip(names, score.tolist()))))}  # fmt: skip


def percent(counts):
    right, found, truth = np.sum(counts, axis=0)
    return {"precision": round(100 * float(right) / max(found, 1), 1), "recall": round(100 * float(right) / max(truth, 1), 1)}  # fmt: skip


def one(job):
    shared, seed = job
    a, b, truth = two_shops(seed, shared=shared)
    begin = time.perf_counter()
    pairs = match(a, b)
    seconds = time.perf_counter() - begin
    ways = {"samething": {(p.a, p.b) for p in pairs}}
    if shared == 0.6:
        ways |= simple_ways(a, b, truth)
    chances = [p.probability for p in pairs]
    return {way: rates(found, truth) for way, found in ways.items()}, chances, (len(a), len(b)), seconds  # fmt: skip


if __name__ == "__main__":
    results = {"shared": {}}
    with ProcessPoolExecutor() as pool:
        for shared in (0.6, 0.0, 0.05, 0.2, 0.95):
            runs = list(pool.map(one, [(shared, seed) for seed in range(1000, 1010)]))
            expected = [chance for r in runs for chance in r[1]]
            if shared == 0.6:
                results["ways"] = {way: percent([r[0][way] for r in runs]) for way in runs[0][0]}
                results["sizes"] = np.mean([r[2] for r in runs], axis=0).tolist()
            _, found, true = np.sum([r[0]["samething"] for r in runs], axis=0).tolist()
            results["shared"][str(shared)] = {**percent([r[0]["samething"] for r in runs]), "expected precision": round(100 * float(np.mean(expected or [0])), 1), "found": found, "true": true}  # fmt: skip
            print(shared, results["shared"][str(shared)])
    results["seconds"] = round(
        float(np.mean([one((0.6, seed))[3] for seed in (1000, 1001, 1002)])), 2
    )
    print(json.dumps({k: v for k, v in results.items() if k != "shared"}, indent=1))
    with open("results.json", "w") as file:
        json.dump(results, file, indent=2)
