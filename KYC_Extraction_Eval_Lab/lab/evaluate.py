"""Compare the base and adapted models on fresh documents: python -m lab.evaluate"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path

from .data import BASE, NEW, sample
from .extract import extract
from .failures import classify
from .store import Store
from .train import load

ROOT = Path(__file__).resolve().parents[1]


def cases(layouts, seed: int, n: int) -> list[dict]:
    rng = random.Random(seed)
    return [sample(rng, layouts) for _ in range(n)]


def score(data: list[dict], got: list[dict]) -> dict:
    fails = [classify(c, g["fields"]) for c, g in zip(data, got)]
    wrong, flagged = [bool(f) for f in fails], [bool(g["reasons"]) for g in got]
    passed = [w for w, f in zip(wrong, flagged) if not f]
    return {"cases": len(data), "all_fields_right": round(1 - sum(wrong) / len(data), 4),
            "fields_right": round(1 - sum(map(len, fails)) / len(data) / 5, 4),
            "causes": dict(Counter(c for f in fails for c in f.values()).most_common()),
            "by_field": dict(Counter(k for f in fails for k in f).most_common()),
            "sent_to_review": round(sum(flagged) / len(data), 4), "wrong_documents": sum(wrong),
            "wrong_caught": sum(w and f for w, f in zip(wrong, flagged)), "accepted": len(passed), "wrong_among_accepted": sum(passed)}


def pick_floor(data, got) -> float:
    """Lowest confidence floor that leaves at most 0.5% errors among accepted documents, chosen on tuning data."""
    wrong = [bool(classify(c, g["fields"])) for c, g in zip(data, got)]
    for floor in [0, .5, .6, .7, .8, .85, .9, .95, .97, .98, .99, .995, .999]:
        ok = [w for w, g in zip(wrong, got) if not g["reasons"] and g["confidence"] >= floor]
        if ok and sum(ok) / len(ok) <= .005:
            return floor
    return .999


def main(n: int = 1000) -> None:
    store, out, runs = Store(), {}, {}
    adapted = load(adapter=True)
    tune = cases(BASE, 501, 500) + cases(NEW, 502, 500)
    out["confidence_floor"] = floor = pick_floor(tune, extract(adapted, [c["text"] for c in tune]))
    sets = {"known_layouts": cases(BASE, 801, n), "new_layouts": cases(NEW, 802, n)}
    for name, model in (("base", load()), ("adapted", adapted)):
        rows, out[name], t = [], {}, time.time()
        for ds, data in sets.items():
            got = extract(model, [c["text"] for c in data], floor)
            out[name][ds] = score(data, got)
            rows += [(ds, i, not (f := classify(c, g["fields"])), bool(g["reasons"]), f) for i, (c, g) in enumerate(zip(data, got))]
        out[name]["ms_per_document"] = round((time.time() - t) * 1000 / (2 * n), 1)
        runs[name] = store.add_run(name, rows)
    out["comparison"] = store.compare(runs["base"], runs["adapted"])
    out["reasons_not_to_ship"] = store.gate(runs["base"], runs["adapted"])
    (ROOT / "results/evals.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
