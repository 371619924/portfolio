"""Runs experiments from settings and keeps every result. A person or a coding agent adds a line of settings, runs the program and reads the table.
python -m lab.run                run everything that is missing, two at a time
python -m lab.run '{"kind": "act", "demos": 60}'    one run"""
import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import faults, quality
from .learn import evaluate, train
from .teach import demonstrate
from .world import World

BASE = {"kind": "act", "demos": 60, "data": "clean", "steps": 3000, "seed": 0}
LOG = Path(__file__).parent.parent / "results" / "runs.jsonl"
TEST = range(100_000, 100_100)                                      # cube positions no policy was trained on


def plan():
    s = range(3)
    return [{**BASE, "kind": k, "demos": n, "seed": i, "steps": 30000 if k == "step" else 3000} for i in s for k in ("act", "diffusion", "step") for n in (10, 30, 100)] + \
           [{**BASE, "data": d, "seed": i} for i in s for d in ("clean", "raw", "dropped", "repaired")] + \
           [{**BASE, "kind": k, "data": "steady", "seed": i, "steps": 30000 if k == "step" else 3000} for i in s for k in ("step", "act")] + \
           [{**BASE, "kind": "step", "seed": i, "steps": 30000} for i in s]


def collect(c, world):
    """Demonstrations for one run. In "raw" half of them have a planted problem, ten percent of each kind.
    In "steady" the teacher's hand does not tremble."""
    r, first, out = np.random.default_rng([c["seed"], 9]), 1000 * (c["seed"] + 1), []
    for i in range(c["demos"]):
        d = demonstrate(world, first + i, 0 if c["data"] == "steady" else .002)
        out.append(faults.spoil(d, faults.KINDS[i % 10], r, world) if c["data"] in ("raw", "dropped", "repaired") and i % 10 < 5 else d)
    if c["data"] in ("dropped", "repaired"):
        out = getattr(quality, {"dropped": "drop", "repaired": "repair"}[c["data"]])(out, quality.inspect(out))
    return out


def one(c):
    torch.set_num_threads(1)
    c = {**BASE, **c}; world, t = World(), time.time()
    demos = collect(c, world); net, scale, loss = train(demos, c["kind"], c["steps"], c["seed"]); mid = time.time()
    r = {**c, "used": len(demos), "loss": round(loss, 4), "train_s": round(mid - t), "stages": evaluate(net, scale, TEST, world)}
    r["success"] = sum(x == 4 for x in r["stages"]) / len(r["stages"]); r["eval_s"] = round(time.time() - mid)
    return r


def name(c):
    return hashlib.sha256(json.dumps({**BASE, **c}, sort_keys=True).encode()).hexdigest()[:12]


def main():
    LOG.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["id"] for l in LOG.read_text().splitlines()} if LOG.exists() else set()
    want = [json.loads(sys.argv[1])] if len(sys.argv) > 1 else plan()
    todo = [c for c in want if name(c) not in done]
    print(f"{len(want) - len(todo)} known, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(2) as pool:
        for c, r in zip(todo, pool.map(one, todo)):
            with LOG.open("a") as f:
                f.write(json.dumps({"id": name(c), **r}) + "\n")
            print({k: r[k] for k in ("kind", "demos", "data", "seed", "used", "success", "train_s", "eval_s")}, flush=True)


if __name__ == "__main__":
    main()
