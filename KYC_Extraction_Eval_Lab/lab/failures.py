"""Name the way each field went wrong, so fixes can target causes and not a single score."""
from __future__ import annotations

from .data import FIELDS
from .extract import supported


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def classify(case: dict, fields: dict | None) -> dict[str, str]:
    """Map each wrong field to a cause."""
    if fields is None:
        return {f: "wrong_shape" for f in FIELDS}
    out = {}
    for f in FIELDS:
        got, want = fields[f], case["fields"][f]
        if got == want:
            continue
        if got in case["distractors"]:
            out[f] = "picked_wrong_item"  # real value, wrong role: the officer's name, the issue date
        elif supported(f, got, case["text"]):
            out[f] = "swapped_field"
        elif distance(got, want) <= 2:
            out[f] = "miscopied"
        else:
            out[f] = "invented"
    return out
