import random
from itertools import permutations

import numpy as np
import pytest

from samething import FIELDS, _Compare, _Pairs, assign, learn, match, one_typo, read
from shops import two_shops


def test_reading_a_title():
    record = read(
        {"title": "Kettle KX7-200, 1500 ml, black (1,5 l)", "brand": "Acme", "price": "20"}
    )
    assert record.numbers == {("l", "1.5"), ("", "200")}
    assert record.words == {"kettle", "kx7", "black"}
    assert (record.brand, record.price) == ("acme", 20.0)
    assert read({"title": "card 1 TB"}).numbers == read({"title": "card 1000GB"}).numbers


def test_typos():
    for a, b in [
        ("kettle", "ketle"),
        ("kettle", "kettles"),
        ("kettle", "kertle"),
        ("kettle", "ekttle"),
        ("kettle", "kettel"),
    ]:
        assert one_typo(a, b) and one_typo(b, a)
    for a, b in [
        ("red", "rod"),
        ("kettle", "nettles"),
        ("kettle", "metal"),
        ("abcdef", "abcfed"),
        ("wh1000xm4", "wh1000xm5"),
    ]:
        assert not one_typo(a, b) and not one_typo(b, a)


def edits(text):
    letters = "abcx"
    places = range(len(text) + 1)
    found = {text[:i] + c + text[i:] for i in places for c in letters} | {
        text[:i] + text[i + 1 :] for i in places
    }
    found |= {text[:i] + c + text[i + 1 :] for i in places[:-1] for c in letters}
    return found | {text[:i] + text[i + 1] + text[i] + text[i + 2 :] for i in places[:-2]}


def test_typos_against_a_list_of_all():
    rng = random.Random(0)
    for _ in range(3000):
        a, b = ("".join(rng.choice("abc") for _ in range(rng.randint(4, 6))) for _ in range(2))
        assert one_typo(a, b) == (b in edits(a)), (a, b)


def test_the_best_pairs():
    for seed in range(300):
        rng = random.Random(seed)
        n, m = rng.randint(1, 5), rng.randint(1, 5)
        weights = {
            (i, j): rng.choice([rng.uniform(-3, 9), float(rng.randint(0, 4))])
            for i in range(n)
            for j in range(m)
            if rng.random() < 0.6
        }
        chosen = assign(weights)
        assert len({i for i, _ in chosen}) == len({j for _, j in chosen}) == len(chosen)
        columns = [*range(m), *[None] * n]
        best = max(
            sum(max(weights.get((i, j), 0), 0) for i, j in enumerate(order))
            for order in set(permutations(columns, n))
        )
        assert sum(weights[pair] for pair in chosen) == pytest.approx(best)


def test_a_small_list():
    a, b, truth = two_shops(1, families=300)
    pairs = match(a, b)
    found = {(p.a, p.b) for p in pairs}
    right = len(found & truth)
    assert right / len(found) > 0.9
    assert right / len(truth) > 0.9
    assert np.mean([p.probability for p in pairs]) == pytest.approx(right / len(found), abs=0.05)
    assert len({p.a for p in pairs}) == len({p.b for p in pairs}) == len(pairs)
    for pair in pairs:
        assert 0.5 < pair.probability <= 1
        assert pair.why.keys() <= FIELDS.keys()


def test_the_order_of_the_lists_does_not_matter():
    a, b, _ = two_shops(2, families=150)
    first = {(p.a, p.b) for p in match(a, b)}
    turned = {(p.b, p.a) for p in match(b, a)}
    assert len(first ^ turned) < 0.1 * len(first), "candidates are chosen for one side"


def levels(a, b):
    """The levels of the first record on the left with all records on the right."""
    a, b = [read(r) for r in a], [read(r) for r in b]
    compare = _Compare(a, b)
    return compare, [compare.levels(a[0], record) for record in b]


def test_missing_things_count_nothing():
    assert levels([{"title": "blue lamp"}], [{"title": "blue lamp", "price": 3}])[1] == [
        [0, 0, -1, -1, -1]
    ]


def test_a_shop_shows_which_words_matter():
    shop = [
        {"title": f"{colour} {thing}"}
        for thing in ("desk", "lamp", "pan")
        for colour in ("blue", "red")
    ]
    compare, found = levels(
        shop, [{"title": "blue desk new"}, {"title": "red desk new"}, {"title": "desk"}]
    )
    assert compare.separate == {
        frozenset(p) for p in [("red", "blue"), ("lamp", "desk"), ("lamp", "pan"), ("desk", "pan")]
    }
    assert [level[1] for level in found] == [0, 2, 1]


def test_amounts():
    titles = ("oil 1000 ml", "oil 1 l 2026", "oil 2 l", "oil 1 kg", "oil")
    _, found = levels([{"title": "oil 1 l"}], [{"title": title} for title in titles])
    assert [level[2] for level in found] == [0, 1, 2, 1, -1]


def test_nothing_in_common():
    assert match([{"title": "tea"}], [{"title": "lamp"}]) == []
    assert match([], []) == []


def test_what_is_learned_makes_sense():
    a, b, _ = two_shops(3, families=300)
    shops = [read(r) for r in a], [read(r) for r in b]
    compare = _Compare(*shops)
    bits, chance = learn(_Pairs(*shops, compare), [_Pairs(shop, shop, compare) for shop in shops])
    for weights in bits:
        assert weights[0] >= 0 >= weights[-1]
        assert sorted(weights, reverse=True) == list(weights)
    assert 0 <= chance.min() and chance.max() <= 1


def test_shops_that_have_nothing_in_common():
    """The same kinds of things and the same brands, but no product is in both shops."""
    a, b, truth = two_shops(4, families=400, shared=0)
    assert not truth
    assert len(match(a, b)) < 0.03 * len(a)
