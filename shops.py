"""Makes up two shops that sell partly the same things, each with its own way of writing."""

import random

THINGS = {
    "kettle": ("water boiler", ["1 l", "1.5 l", "1.7 l", "2 l"], (20, 80)), "headphones": ("headset", [], (30, 300)),
    "backpack": ("rucksack", ["15 l", "20 l", "30 l"], (40, 150)), "drill": ("power drill", ["500 w", "750 w", "1000 w"], (50, 250)),
    "coffee beans": ("coffee", ["250 g", "500 g", "1 kg"], (6, 30)), "desk lamp": ("lamp", [], (15, 90)),
    "memory card": ("sd card", ["64 gb", "128 gb", "256 gb", "1 tb"], (10, 120)), "shampoo": ("hair shampoo", ["200 ml", "400 ml", "750 ml"], (3, 20)),
    "olive oil": ("oil", ["250 ml", "500 ml", "1 l"], (5, 35)), "frying pan": ("pan", ["20 cm", "24 cm", "28 cm"], (15, 100)),
}  # fmt: skip
COLOURS = ["black", "white", "red", "blue", "green", "grey", "silver"]
COLOURED = {"kettle", "headphones", "backpack", "desk lamp", "frying pan"}
SYLLABLES = [
    "ba",
    "do",
    "fen",
    "gra",
    "hil",
    "jo",
    "ka",
    "lum",
    "mer",
    "nor",
    "pex",
    "qui",
    "ros",
    "san",
    "tor",
    "ul",
    "vik",
    "wes",
    "yar",
    "zen",
]
FILLER = ["new", "original", "best price", "top quality", "2026 edition", "sale"]
OTHER_UNITS = {"ml": ("cl", 0.1), "gb": ("gb", 1), "g": ("kg", 0.001), "l": ("ml", 1000), "cm": ("mm", 10), "kg": ("g", 1000), "w": ("w", 1), "tb": ("gb", 1000)}  # fmt: skip


def word(rng, parts=2):
    return "".join(rng.choice(SYLLABLES) for _ in range(parts))


def typo(rng, text):
    i = rng.randrange(1, len(text))
    return rng.choice([text[:i] + text[i + 1 :], text[:i] + rng.choice("aeinrst") + text[i:]])


def write(rng, product, style):
    """How a shop puts it. Style 0 is tidy, style 1 is not."""
    brand, model, thing, size, colour, price = product
    if style == 0:
        parts = [brand, model, thing, size, colour]
        shown = brand
    else:
        if size and rng.random() < 0.4:
            number, unit = size.split()
            unit, factor = OTHER_UNITS[unit]
            size = f"{float(number) * factor:g}{unit}"
        parts = [rng.choice(["", brand]), THINGS[thing][0] if rng.random() < 0.6 else thing, model, colour, size]  # fmt: skip
        parts = [p for i, p in enumerate(parts) if i == 2 or rng.random() > 0.08]
        parts += [rng.choice(FILLER)] * (rng.random() < 0.4)
        parts = [typo(rng, p) if p.isalpha() and len(p) > 4 and rng.random() < 0.06 else p for p in parts]  # fmt: skip
        shown = brand if rng.random() < 0.7 else ""
        price = round(price * rng.choice([1, 1, 0.98, 0.95, 1.05, 0.9, 1.15, 0.7]), 2)
    record = {"title": " ".join(p for p in parts if p).title(), "price": price if rng.random() < 0.95 else None}  # fmt: skip
    if shown:
        record["brand"] = shown.title()
    return record


def two_shops(seed, families=700, shared=0.6):
    """Returns two lists of records and the set of true pairs. Most products come in several sizes or
    colours, and the shops do not have the same ones. `shared` is the share that both have."""
    rng = random.Random(seed)
    brands = [word(rng) for _ in range(40)]
    a, b = [], []
    for _ in range(families):
        thing = rng.choice(list(THINGS))
        _, sizes, (low, high) = THINGS[thing]
        brand, model = rng.choice(brands), word(rng) if rng.random() < 0.6 else f"{word(rng, 1)}{rng.randrange(100, 999)}"  # fmt: skip
        base = rng.uniform(low, high)
        variants = [(s, c) for s in sizes or [""] for c in (COLOURS if thing in COLOURED else [""])]
        for size, colour in rng.sample(variants, min(len(variants), rng.randint(1, 5))):
            price = round(base * (1 + 0.35 * (sizes.index(size) if size else 0)), 2)
            product = (brand, model, thing, size, colour, price)
            where = "both" if rng.random() < shared else rng.choice("ab")
            if where != "b":
                a.append((product, write(rng, product, 0)))
            if where != "a":
                b.append((product, write(rng, product, 1)))
    rng.shuffle(a)
    rng.shuffle(b)
    place = {product: j for j, (product, _) in enumerate(b)}
    truth = {(i, place[product]) for i, (product, _) in enumerate(a) if product in place}
    return [r for _, r in a], [r for _, r in b], truth
