"""Run the model on documents and check its answers without knowing the right ones."""
from __future__ import annotations

import re
from datetime import date

import torch

from .data import COUNTRIES, END, FIELDS, MONTHS, START, parse
from .model import GPT

DATE = re.compile(rf"(\d{{4}})-(\d\d)-(\d\d)|(\d{{1,2}}) ({'|'.join(MONTHS)}) (\d{{4}})|({'|'.join(MONTHS)}) (\d{{1,2}}), (\d{{4}})")


@torch.inference_mode()
def generate(model: GPT, texts: list[str], limit: int = 80) -> list[tuple[str, list[float]]]:
    """Greedy decoding in a batch. Returns each answer with the probability of every character."""
    prompts = [[ord(c) if ord(c) < 128 else ord("?") for c in t + START] for t in texts]
    n = max(map(len, prompts))
    if n + limit > 288:
        raise ValueError("document is too long for this model")
    pad = torch.tensor([n - len(p) for p in prompts])  # pad on the left so answers line up
    ids = torch.tensor([[0] * (n - len(p)) + p for p in prompts])
    real = torch.arange(n)[None] >= pad[:, None]
    mask = (torch.ones(n, n, dtype=torch.bool).tril()[None] & real[:, None]) | torch.eye(n, dtype=torch.bool)[None]
    caches = [{} for _ in model.blocks]
    logits = model(ids, (torch.arange(n)[None] - pad[:, None]).clamp(min=0), mask[:, None], caches)[:, -1]
    out, probs, live = [[] for _ in texts], [[] for _ in texts], torch.ones(len(texts), dtype=torch.bool)
    for step in range(limit):
        p, c = logits.softmax(-1).max(-1)
        for i in live.nonzero().flatten().tolist():
            if c[i] == ord(END):
                live[i] = False
            else:
                out[i].append(chr(c[i]))
                probs[i].append(float(p[i]))
        if not live.any():
            break
        real = torch.cat([real, torch.ones(len(texts), 1, dtype=torch.bool)], 1)
        logits = model(c[:, None], (n + step - pad)[:, None], real[:, None, None], caches)[:, -1]
    return [("".join(o), p) for o, p in zip(out, probs)]


def dates_in(text: str) -> set[str]:
    found = set()
    for y, m, d, d2, m2, y2, m3, d3, y3 in DATE.findall(text):
        a = (y, m, d) if y else (y2, MONTHS.index(m2) + 1, d2) if y2 else (y3, MONTHS.index(m3) + 1, d3)
        found.add("%04d-%02d-%02d" % tuple(map(int, a)))
    return found


def supported(field: str, value: str, text: str) -> bool:
    """Is this value actually in the document?"""
    if field in ("born", "expires"):
        return value in dates_in(text)
    if field == "country":
        return any(code == value and re.search(rf"\b{name}\b", text) for name, code in COUNTRIES.items())
    return bool(value) and re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text) is not None


def check(text: str, out: str, probs: list[float], floor: float) -> dict:
    """Fields, plus every reason a person should look at them."""
    fields = parse(out)
    if fields is None:
        return {"fields": None, "reasons": ["answer has the wrong shape"], "confidence": 0.0}
    reasons, at, low = [], 0, 1.0
    for f in FIELDS:
        p = min(probs[at:at + len(fields[f]) + 1], default=0.0)
        at += len(fields[f]) + 1
        low = min(low, p)
        if not supported(f, fields[f], text):
            reasons.append(f"{f} is not in the document")
        elif p < floor:
            reasons.append(f"{f} is uncertain")
    try:
        born, expires = date.fromisoformat(fields["born"]), date.fromisoformat(fields["expires"])
        if expires <= born:
            reasons.append("expiry is before birth")
    except ValueError:
        pass  # already reported as not in the document
    return {"fields": fields, "reasons": reasons, "confidence": round(low, 4)}


def extract(model: GPT, texts: list[str], floor: float = 0.0, size: int = 100) -> list[dict]:
    out = []
    for i in range(0, len(texts), size):
        part = texts[i:i + size]
        out += [check(t, o, p, floor) for t, (o, p) in zip(part, generate(model, part))]
    return out
