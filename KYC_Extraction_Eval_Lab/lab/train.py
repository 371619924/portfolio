"""Pretrain on known layouts, then adapt to new ones: python -m lab.train"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import BASE, END, NEW, START, sample, target
from .model import GPT

ROOT = Path(__file__).resolve().parents[1]


def batch(items: list[dict]):
    """Loss counts only on the answer, not on the document."""
    rows, marks = [], []
    for s in items:
        q, a = [ord(c) for c in s["text"] + START], [ord(c) for c in target(s["fields"]) + END]
        rows.append(q + a)
        marks.append([0] * (len(q) - 1) + [1] * len(a))
    n = max(map(len, rows))
    ids = torch.tensor([r + [0] * (n - len(r)) for r in rows])
    return ids[:, :-1], ids[:, 1:], torch.tensor([m + [0] * (n - 1 - len(m)) for m in marks], dtype=torch.float)


def fit(model: GPT, draw, steps: int, lr: float, size: int = 32, log=None) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for i in range(steps):
        x, y, m = batch([draw() for _ in range(size)])
        logits = model(x, torch.arange(x.shape[1]))
        loss = (F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none") * m.flatten()).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if log and i % 200 == 0:
            log(f"{i} loss {loss.item():.4f} {time.time() - t0:.0f}s")
    return time.time() - t0


def main(steps: int = 9000) -> None:
    torch.manual_seed(0)
    rng, model = random.Random(0), GPT()
    log = lambda s: print(s, flush=True)  # noqa: E731
    seconds = fit(model, lambda: sample(rng), steps, 2e-3, log=log)
    (ROOT / "models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "models/base.pt")
    info = {"parameters": sum(p.numel() for p in model.parameters()), "pretrain_steps": steps, "pretrain_seconds": round(seconds)}

    (ROOT / "results/training.json").write_text(json.dumps(info, indent=2))
    adapt()


def adapt(replay: float = 0.5) -> None:
    """Teach the new layouts from 400 labeled documents.

    Trained on those alone, the model forgot most of what it knew. So half of every batch
    comes from the known layouts.
    """
    torch.manual_seed(1)
    rng, model, log = random.Random(1), load(), lambda s: print(s, flush=True)
    info = json.loads((ROOT / "results/training.json").read_text())
    examples = [sample(random.Random(10_000 + i), NEW) for i in range(400)]
    model.train().add_lora()
    seconds = fit(model, lambda: sample(rng) if rng.random() < replay else rng.choice(examples), 700, 3e-3, log=log)
    torch.save(model.adapters(), ROOT / "models/new_layouts.pt")
    info |= {"adapter_parameters": sum(v.numel() for v in model.adapters().values()), "adapter_examples": len(examples), "adapter_seconds": round(seconds), "replay": replay}
    (ROOT / "results/training.json").write_text(json.dumps(info, indent=2))
    log(json.dumps(info))


def load(adapter: bool = False) -> GPT:
    m = GPT()
    m.load_state_dict(torch.load(ROOT / "models/base.pt", weights_only=True))
    if adapter:
        m.add_lora().load_state_dict(torch.load(ROOT / "models/new_layouts.pt", weights_only=True), strict=False)
    return m.eval()


if __name__ == "__main__":
    main()
