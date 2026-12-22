"""Finds the same product in the lists of two shops, although each describes it in its own words.

Every pair of records that shares rare words is compared in several ways. How much each of these
comparisons counts is not set by hand, and nobody has to give examples of right answers. The trick is
that a shop does not list the same product twice. So all pairs within one shop are examples of things
that are similar and still different. What is more common between the shops than within a shop must
come from products that both of them have.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np

UNITS = {"ml": ("l", 0.001), "cl": ("l", 0.01), "l": ("l", 1), "g": ("kg", 0.001), "kg": ("kg", 1), "mm": ("m", 0.001), "cm": ("m", 0.01), "m": ("m", 1), "gb": ("gb", 1), "tb": ("gb", 1000), "w": ("w", 1), "kw": ("w", 1000)}  # fmt: skip
AMOUNT = re.compile(rf"(\d+(?:[.,]\d+)?)\s*({'|'.join(sorted(UNITS, key=len, reverse=True))})\b")
FIELDS = {
    "words": [
        "nearly all shared",
        "most shared",
        "half shared",
        "some shared",
        "hardly any shared",
    ],
    "variant": ["the same", "only on one side", "different"],
    "numbers": ["the same", "more on one side", "different"],
    "brand": ["the same", "similar", "different"],
    "price": ["the same", "close", "somewhat different", "very different"],
}
CANDIDATES = 12  # For every record, only the most similar ones on the other side are looked at.


class Record(NamedTuple):
    words: frozenset[str]  # also codes such as xm5
    numbers: frozenset[tuple[str, str]]  # (unit, amount), such as ("l", "0.5") or ("", "2026")
    brand: str
    price: float | None


class Pair(NamedTuple):
    a: int
    b: int
    probability: float
    why: dict[str, tuple[str, float]]  # {field: (what was seen, bits for or against)}


def read(record: Mapping[str, Any]) -> Record:
    text, numbers = str(record["title"]).lower(), set()
    for amount, unit in AMOUNT.findall(text):
        base, factor = UNITS[unit]
        numbers.add((base, f"{float(amount.replace(',', '.')) * factor:.6g}"))
    words = set(re.findall(r"\w+", AMOUNT.sub(" ", text)))
    plain = {word for word in words if word.isdigit()}
    numbers |= {("", word) for word in plain}
    price = record.get("price")
    return Record(frozenset(words - plain), frozenset(numbers), str(record.get("brand") or "").lower(), float(price) if price else None)  # fmt: skip


def one_typo(a: str, b: str) -> bool:
    """One letter is wrong, missing or too much, or two neighbours changed places. In short words and
    in codes, every letter counts."""
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 1 or not (a + b).isalpha():
        return False
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    x, y = a[i:], b[i:]
    return x[1:] == y[1:] or x[1:] == y or x == y[1:] or (x[:2] == y[1::-1] and x[2:] == y[2:])


class _Compare:
    """Knows how rare every word is in the two lists, and which words separate products."""

    def __init__(self, a: list[Record], b: list[Record]) -> None:
        seen = Counter(w for r in a + b for w in r.words | r.numbers)
        self.weight = {w: float(np.log1p((len(a) + len(b)) / n)) ** 2 for w, n in seen.items()}
        self.separate = self._separating(a) | self._separating(b)
        self.telling = frozenset().union(*self.separate)

    @staticmethod
    def _separating(records: list[Record]) -> set[frozenset[str]]:
        """If a shop has two products and only one word is different, this word matters to the shop,
        as in "red" and "blue". One such case could be an accident, two are enough."""
        same = defaultdict(set)
        for r in records:
            for word in r.words:
                same[r.words - {word}, r.numbers].add(word)
        pairs = Counter(frozenset(p) for words in same.values() for p in combinations(sorted(words), 2))  # fmt: skip
        return {pair for pair, count in pairs.items() if count >= 2}

    def levels(self, a: Record, b: Record) -> list[int]:
        """The level that was seen for every field, or -1 if one side says nothing about it."""
        both, left, right = a.words & b.words, set(a.words - b.words), set(b.words - a.words)
        shared = sum(self.weight[w] for w in both)
        for word in sorted(left):
            if other := next((w for w in sorted(right) if one_typo(word, w)), None):
                left.remove(word)
                right.remove(other)
                shared += (self.weight[word] + self.weight[other]) / 2
        shorter = min(sum(self.weight[w] for w in words) for words in (a.words, b.words))
        level = [_level(shared / (shorter or 1), (0.9, 0.7, 0.5, 0.25))]
        apart = any(frozenset((x, y)) in self.separate for x in left for y in right)
        level.append(2 if apart else any(w in self.telling for w in left | right))
        mine, theirs = a.numbers - b.numbers, b.numbers - a.numbers
        clash = {unit for unit, _ in mine} & {unit for unit, _ in theirs}
        level.append(2 if clash else bool(mine or theirs) if a.numbers and b.numbers else -1)
        level.append(-1 if not a.brand or not b.brand else 0 if a.brand == b.brand else 2 - one_typo(a.brand, b.brand))  # fmt: skip
        known = a.price and b.price
        level.append(_level(min(a.price, b.price) / max(a.price, b.price), (0.97, 0.85, 0.6)) if known else -1)  # fmt: skip
        return level


class _Pairs:
    """For every record on the left, the records on the right that share the rarest words with it."""

    def __init__(self, left: list[Record], right: list[Record], compare: _Compare) -> None:
        index = defaultdict(list)
        for j, record in enumerate(right):
            for word in record.words | record.numbers:
                index[word].append(j)
        often = 50 + len(right) // 20
        found = []
        for i, record in enumerate(left):
            score: dict[int, float] = defaultdict(float)
            for word in sorted(record.words | record.numbers, key=str):
                if len(index[word]) <= often:
                    for j in index[word]:
                        if left is not right or i != j:
                            score[j] += compare.weight[word]
            best = sorted(score, key=lambda j: (-score[j], j))[:CANDIDATES]
            found += [(i, j, score[j]) for j in best]
        self.left = np.array([i for i, _, _ in found], dtype=int)
        self.right = np.array([j for _, j, _ in found], dtype=int)
        self.score = np.array([s for _, _, s in found])
        self.levels = np.array([compare.levels(left[i], right[j]) for i, j, _ in found], dtype=int).reshape(-1, len(FIELDS))  # fmt: skip

    def best(self, side: np.ndarray) -> np.ndarray:
        """The pair with the highest score for every record on one side."""
        order = np.lexsort((-self.score, side))
        return order[np.diff(side[order], prepend=-1) != 0]


def _level(value: float, limits: Iterable[float]) -> int:
    return sum(value < limit for limit in limits)


def learn(between: _Pairs, within: Sequence[_Pairs], rounds: int = 8) -> tuple[list[np.ndarray], np.ndarray]:  # fmt: skip
    """Takes the best partner of every record in the other shop, and the best one in its own shop. The
    second kind is always wrong. A logistic regression learns to tell the two kinds apart. Then
    the best partners are chosen again, with the new weights. Returns the bits for every level of
    every field, and for every pair between the shops the probability that it is a match."""
    sizes = [len(names) for names in FIELDS.values()]
    known = np.concatenate([pairs.levels for pairs in within])
    average = [[np.mean(known[known[:, f] >= 0, f] >= k) if (known[:, f] >= 0).any() else 0.0 for k in range(1, n)] for f, n in enumerate(sizes)]  # fmt: skip

    def steps(levels: np.ndarray) -> np.ndarray:
        """For every field, is it at least one step from the best level, at least two, and so on? If
        nothing is known, the average is used, so it counts neither for nor against."""
        parts = [np.where(levels[:, f] >= 0, levels[:, f] >= k + 1, average[f][k]) for f, n in enumerate(sizes) for k in range(n - 1)]  # fmt: skip
        return np.array(parts, dtype=float).T

    def chosen() -> tuple[np.ndarray, list[np.ndarray]]:
        across = np.concatenate([between.best(between.left), between.best(between.right)])
        return across, [pairs.best(pairs.left) for pairs in within]

    seen = {id(pairs): steps(pairs.levels) for pairs in (between, *within)}
    for _ in range(rounds):
        across, inside = chosen()
        both = [seen[id(between)][across], *(seen[id(p)][rows] for p, rows in zip(within, inside))]
        weights = _logistic(np.concatenate(both), np.arange(sum(map(len, both))) < len(across))
        for pairs in (between, *within):
            pairs.score = seen[id(pairs)] @ weights[:-1] + weights[-1]
    across, inside = chosen()
    control = np.concatenate([pairs.score[rows] for pairs, rows in zip(within, inside)])
    # At low scores there are hardly any matches. There, the two kinds show how many of the best
    # partners in the other shop are wrong as well.
    low = np.median(control)
    wrong = min(1.0, float(np.mean(between.score[across] <= low) / np.mean(control <= low)))
    times = np.exp(between.score) * len(control) / len(across)  # as common as within a shop
    bits, at = [], 0
    for f, n in enumerate(sizes):
        part = weights[at : at + n - 1] / np.log(2)
        bits.append(np.cumsum([0, *part]) - part @ average[f])
        at += n - 1
    return bits, np.clip(1 - wrong / times, 0, 1)


def _logistic(x: np.ndarray, y: np.ndarray, pull: float = 1.0) -> np.ndarray:
    """Newton's method. Every step away from the best level may only count against a match, so
    weights that come out positive are set to zero. Two shops can write differently, but that is no
    reason to believe in a match. All weights are pulled to zero a little, except for the constant."""
    x = np.c_[x, np.ones(len(x))]
    pulls = np.append(np.full(x.shape[1] - 1, pull), 1e-6)
    used = np.ones(x.shape[1], dtype=bool)
    while True:
        weights, part = np.zeros(x.shape[1]), x[:, used]
        for _ in range(50):
            p = 1 / (1 + np.exp(-part @ weights[used]))
            slope = part.T @ (y - p) - pulls[used] * weights[used]
            step = np.linalg.solve((part.T * (p * (1 - p))) @ part + np.diag(pulls[used]), slope)
            weights[used] += step
            if np.abs(step).max() < 1e-8:
                break
        if not (weights[:-1] > 0).any():
            return weights
        used[:-1] &= weights[:-1] < 0


def assign(weights: Mapping[tuple[int, int], float]) -> list[tuple[int, int]]:
    """Picks pairs so that nothing is used twice and the sum of the weights is as large as possible.
    Only positive weights are used. This is the Hungarian method, one connected group at a time."""
    weights = {pair: w for pair, w in weights.items() if w > 0}
    near = defaultdict(list)
    for i, j in weights:
        near["a", i].append(("b", j))
        near["b", j].append(("a", i))
    done, chosen = set(), []
    for start in near:
        if start in done:
            continue
        group, todo = {start}, [start]
        while todo:
            for node in near[todo.pop()]:
                if node not in group:
                    group.add(node)
                    todo.append(node)
        done |= group
        rows, columns = (sorted(i for side, i in group if side == s) for s in "ab")
        # Every row also has a column of its own that costs nothing. It means no partner.
        cost = np.zeros((len(rows), len(columns) + len(rows)))
        for r, i in enumerate(rows):
            cost[r, : len(columns)] = [-weights.get((i, j), -1.0) for j in columns]
        for r, c in enumerate(_hungarian(cost)):
            if c < len(columns) and (rows[r], columns[c]) in weights:
                chosen.append((rows[r], columns[c]))
    return sorted(chosen)


def _hungarian(cost: np.ndarray) -> list[int]:
    """The cheapest column for every row, at least as many columns as rows. Adds one row at a time and
    rearranges the others along the cheapest path."""
    n, m = cost.shape
    u, v, row_of = np.zeros(n + 1), np.zeros(m + 1), np.full(m + 1, -1)
    for i in range(n):
        row_of[m], at = i, m
        least, way, used = np.full(m + 1, np.inf), np.full(m + 1, m), np.zeros(m + 1, bool)
        while row_of[at] >= 0:
            used[at] = True
            r = row_of[at]
            now = np.append(cost[r] - u[r] - v[:m], np.inf)
            better = ~used & (now < least)
            least[better], way[better] = now[better], at
            following = int(np.argmin(np.where(used, np.inf, least)))
            step = least[following]
            u[row_of[used]] += step
            v[used] -= step
            least[~used] -= step
            at = following
        while at != m:
            row_of[at] = row_of[way[at]]
            at = way[at]
    result = [0] * n
    for c in range(m):
        if row_of[c] >= 0:
            result[row_of[c]] = c
    return result


def match(a: Sequence[Mapping], b: Sequence[Mapping]) -> list[Pair]:
    """Records are dictionaries with a "title", and if known a "brand" and a "price". Returns the
    pairs that are more likely the same thing than not, the surest first."""
    shops = [read(r) for r in a], [read(r) for r in b]
    compare = _Compare(*shops)
    between, within = _Pairs(*shops, compare), [_Pairs(shop, shop, compare) for shop in shops]
    if not len(between.left) or not all(len(pairs.left) for pairs in within):
        return []
    bits, chance = learn(between, within)
    safe = np.clip(chance, 1e-9, 1 - 1e-9)
    pairs = list(zip(between.left.tolist(), between.right.tolist()))
    row = {pair: r for r, pair in enumerate(pairs)}
    found = []
    for pair in assign(dict(zip(pairs, np.log2(safe / (1 - safe)).tolist()))):
        why = {name: (names[level], round(float(bits[f][level]), 1)) for f, ((name, names), level) in enumerate(zip(FIELDS.items(), between.levels[row[pair]])) if level >= 0}  # fmt: skip
        found.append(Pair(*pair, float(chance[row[pair]]), why))
    return sorted(found, key=lambda pair: (-pair.probability, pair.a))
