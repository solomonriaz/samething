# samething

[![tests](https://github.com/solomonriaz/samething/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/samething/actions/workflows/tests.yml)

Finds the same product in the lists of two shops, although each describes it in its own words. It says how sure it is and why, and it needs no examples of right answers. In made-up shops with about 1,500 products each, 95.7% of the pairs it finds are right, and it finds 96.2% of the pairs there are. Simple weights that were counted with the help of the right answers find 82.0%.

```python
from samething import match
from shops import two_shops

a, b, truth = two_shops(seed=7)
pairs = match(a, b)
print(len(pairs), "pairs,", sum((p.a, p.b) in truth for p in pairs), "are right")

pair = pairs[700]
print(a[pair.a]["title"], "|", b[pair.b]["title"])
for name, (seen, bits) in pair.why.items():
    print(f"  {bits:+} {name}: {seen}")
```

```
1160 pairs, 1099 are right
Graqui Dosan Frying Pan 24 Cm Green | Graqui Pan Dosan Green 240Mm
  +3.4 words: nearly all shared
  +1.7 variant: the same
  +1.3 numbers: the same
  +0.7 brand: the same
```

The numbers behind the plus signs are bits. One more bit means that it speaks twice as strongly for a match.

## Inspired by Palantir

The [Ontology](https://www.palantir.com/docs/foundry/ontology/overview/) in Foundry puts a layer over tables that speaks about real things, such as products and orders. Before two tables can speak about the same thing, somebody has to find out which rows mean the same thing. That is a hard and old problem, and it made me curious. This project is only about products. It is not made for people.

This is an independent project. It is not affiliated with Palantir.

## How it works

**The trick.** A shop does not list the same product twice. So all pairs within one shop are examples of things that are similar and still different, for example two sizes of the same shampoo. For every record, the best partner in the other shop and the best partner in its own shop are looked up. The second kind is always wrong. What is more common in the first kind must come from products that both shops have. A logistic regression learns to tell the two apart, then the best partners are chosen again with the new weights, eight times.

The same idea is used to identify proteins, where the wrong partners are made up on purpose ([Elias and Gygi 2007](https://doi.org/10.1038/nmeth1019), [Käll and others 2007](https://doi.org/10.1038/nmeth1113)). The usual way to compare records is the model of [Fellegi and Sunter](https://doi.org/10.1080/01621459.1969.10501049) from 1969.

**The shops also teach which words matter.** If a shop has two products whose titles only differ in "red" and "blue", these words separate products. Words such as "new" and "sale" never do that.

**Only agreement counts for a match.** Shops write differently, and a difference in style must not look like evidence. So every step away from agreement can only lower the probability. Without this rule, two shops that had nothing in common got more than a hundred pairs. With it, they get none.

**One partner at most.** The pairs are chosen so that nothing is used twice and the sum of the evidence is as large as possible.

## Results

From `results.json`, written by `python benchmark.py`. Ten pairs of shops with made-up products that I did not look at while building this. Most products come in several sizes and colours. One shop leaves things out, writes "50 cl" instead of "500 ml", makes typing mistakes and adds words such as "best price".

| Way | Found pairs that are right | True pairs that are found |
| --- | --- | --- |
| Titles with exactly the same words | 99.9% | 7.8% |
| Shared words, with the limit that is best for the right answers | 83.4% | 88.1% |
| All clues, weights counted from the right answers | 97.8% | 82.0% |
| `samething`, without any answers | 95.7% | 96.2% |

Comparing two shops takes 0.61 seconds.

## Where it fails

If the shops have little in common, there is not much to learn from:

| Products that both shops have | Pairs found | Right | The program expected | Share of true pairs found |
| --- | --- | --- | --- | --- |
| 0% | 0 |  |  | there are none |
| 5% | 951 | 27.4% | 61.8% | 26.7% |
| 20% | 4,118 | 83.4% | 74.5% | 91.8% |
| 60% | 11,591 | 95.7% | 93.9% | 96.2% |
| 95% | 17,783 | 99.5% | 99.1% | 97.4% |

With 5% in common, most pairs are wrong, and the program believes that more than half of them are right. From 20% on it is on the careful side.

It also needs lists that are long enough, and it breaks if a shop does have doubles, because then the examples of different things are no longer different.

## Run it

```
git clone https://github.com/solomonriaz/samething
cd samething
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- The shops are made up. Real lists are messier, and the numbers will be lower there.
- It knows titles, brands and prices, and a handful of units. Other fields need a few lines of code.
- Words are compared as they are. It does not know that a rucksack is a backpack.

## License

MIT, for the code in this repository.
